import os
import time
from pathlib import Path
import torch
import torch.nn as nn
from torch.nn import functional as F
import json
from safetensors.torch import load_file
from huggingface_hub import hf_hub_download

from utils_tokenizer import Qwen3Tokenizer
from config import get_model_config, load_weights_into_qwen
from utils_model import *
from utils_generation import *
from utils_evaluation import *
from utils_power import measure_power
    
# Select which model to use via the following flag; only one can be True
USE_BASE_MODEL = True
USE_REASONING_MODEL = False
USE_INSTRUCT_MODEL = False
if (USE_BASE_MODEL + USE_REASONING_MODEL + USE_INSTRUCT_MODEL) != 1:
    raise AttributeError("Only one of the options above can be True.")

CHOOSE_MODEL = "8B"  # Options: "4B", "8B", "14B"
MAX_NEW_TOKENS = PPL_CONTEXT_TOKENS = 2048  # Options: 2048, 4096, 8192
EVALUATION_DATASET = "wikitext-103"  # Options: "wikitext-2", "wikitext-103"
PPL_STRIDE = PPL_CONTEXT_TOKENS // 2

USE_FLASH_ATTENTION = True  # Options: True, False
USE_COMPILE = True  # Options: True, False
print(f"[INFO] Using model: Qwen3-{CHOOSE_MODEL}. With Context size: {PPL_CONTEXT_TOKENS}.\
    Compile: {USE_COMPILE}. Flash attention: {USE_FLASH_ATTENTION}.\n")

if __name__ == "__main__":
    
    QWEN3_CONFIG = get_model_config(CHOOSE_MODEL)
    model = Qwen3Model(QWEN3_CONFIG, use_flash_attention=USE_FLASH_ATTENTION)

    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"[INFO] Using device: {device}")

    if (USE_REASONING_MODEL == True) or (USE_INSTRUCT_MODEL == True):
        repo_id = f"Qwen/Qwen3-{CHOOSE_MODEL}"
    else:
        repo_id = f"Qwen/Qwen3-{CHOOSE_MODEL}-Base"

    # =================================================================
    # 1. Load model weights 
    # =================================================================
    # IMPORTANT: Change this path to your desired folder to store model weights
    MODEL_HUD_FOLDER_1 = "/sciclone/home/tnguyen10/Desktop/LLM_Quantization/model/"
    MODEL_HUD_FOLDER_2 = "/scratch/tnguyen10/"

    if os.path.exists(MODEL_HUD_FOLDER_1):
        MODEL_HUD_FOLDER = MODEL_HUD_FOLDER_1
    elif os.path.exists(MODEL_HUD_FOLDER_2):
        MODEL_HUD_FOLDER = MODEL_HUD_FOLDER_2
    else:
        raise ValueError("Please update the MODEL_HUD_FOLDER.")

    local_dir = Path(repo_id).parts[-1]
    local_dir = os.path.join(MODEL_HUD_FOLDER, local_dir)
    if not os.path.isdir(local_dir):
        raise FileNotFoundError(f"Model folder does not exist: {local_dir}")
    print(f"[INFO] Loading model weights from disk: {local_dir} \n")

    if CHOOSE_MODEL == "0.6B":
        weights_file = os.path.join(local_dir, "model.safetensors")
        if not os.path.isfile(weights_file):
            raise FileNotFoundError(f"Missing weights file: {weights_file}")
        weights_dict = load_file(weights_file)
    else:
        repo_dir = local_dir
        index_path = os.path.join(repo_dir, "model.safetensors.index.json")
        if not os.path.isfile(index_path):
            raise FileNotFoundError(f"Missing index file: {index_path}")

        with open(index_path, "r") as f:
            index = json.load(f)

        weights_dict = {}

        shard_files = sorted(set(index["weight_map"].values()))

        for filename in shard_files:
            shard_path = os.path.join(repo_dir, filename)

            if not os.path.isfile(shard_path):
                raise FileNotFoundError(f"Missing shard file: {shard_path}")

            shard = load_file(shard_path)
            weights_dict.update(shard)

    load_weights_into_qwen(model, QWEN3_CONFIG, weights_dict)
    model = model.to(device=device, dtype=torch.bfloat16)
    model.eval()
    
    print(f"[INFO] Model weights loaded successfully. \n")
    del weights_dict

    # ================================================================
    # 2. Load tokenizer
    # ================================================================
    if (USE_REASONING_MODEL == True) or (USE_INSTRUCT_MODEL == True):
        tokenizer_file_path = f"Qwen3-{CHOOSE_MODEL}/tokenizer.json"
    else:
        tokenizer_file_path = f"Qwen3-{CHOOSE_MODEL}-Base/tokenizer.json"
    tokenizer_file_path = os.path.join(MODEL_HUD_FOLDER, tokenizer_file_path)

    hf_hub_download(repo_id=repo_id, filename="tokenizer.json", local_dir=local_dir)

    if (USE_REASONING_MODEL == True) or (USE_INSTRUCT_MODEL == True):
        tokenizer = Qwen3Tokenizer(
            tokenizer_file_path=tokenizer_file_path,
            repo_id=repo_id,
            apply_chat_template=True,
            add_generation_prompt=True,
            add_thinking=USE_REASONING_MODEL)
        evaluation_tokenizer = Qwen3Tokenizer(
            tokenizer_file_path=tokenizer_file_path,
            repo_id=repo_id,
            apply_chat_template=False,
            add_generation_prompt=False,
            add_thinking=False
            )
        print(f"\n[INFO] To avoid chat template and generation prompt,\
            we use a separate tokenizer for evaluation. \n")

    else:
        tokenizer = Qwen3Tokenizer(
            tokenizer_file_path=tokenizer_file_path,
            repo_id=repo_id,
            apply_chat_template=False,
            add_generation_prompt=False,
            add_thinking=False)
        evaluation_tokenizer = tokenizer
        
    # ================================================================
    # 3. Text generation
    # ================================================================
    model.eval()
    if USE_COMPILE:
        model = torch.compile(model)
    
    dtypes = {p.dtype for p in model.parameters()}
    assert dtypes == {torch.bfloat16}
    print("\n[INFO] BF16 model loaded successfully. Start evaluation... \n")

    # # list_prompts = ["What is the capital of VietNam?"]
    # list_prompts = ["Briefly describe the Vietnames culture."]

    # for idx, prompt in enumerate(list_prompts):
    #     input_token_ids = tokenizer.encode(prompt)
    #     input_token_ids_tensor = torch.tensor(input_token_ids, device=device)

    #     generated_text = func_generate_text(
    #         model=model,
    #         token_ids=input_token_ids_tensor,
    #         max_new_tokens=MAX_NEW_TOKENS,
    #         eos_token_id=tokenizer.eos_token_id
    #     )

    #     response = get_clean_generated_text(generated_text, tokenizer)
    #     print(f"{idx}. Generated response: {response} \n")
    
    # ================================================================
    # 3. Measure latency
    # ================================================================
    print(f"[INFO] Start Evaluation... ")
    samples = load_wikitext_single_text(dataset_name=EVALUATION_DATASET, split="validation")
    samples = evaluation_tokenizer.encode(samples)
    chunk_tokens = samples[0:PPL_CONTEXT_TOKENS]
    input_ids = torch.tensor(chunk_tokens, dtype=torch.long, device=device)
    print(f"[INFO] Input tokens: {input_ids.shape}")

    # Warm-up
    with torch.no_grad():
        out_ids = model(input_ids)
    torch.cuda.synchronize()
    print(f"[INFO] Output tokens: {out_ids.shape}")
    
    # Profiler to check each kernel execution time
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ],
        record_shapes=True,
        profile_memory=True,
        with_stack=True
    ) as prof:
        with torch.no_grad():
            out_ids = model(input_ids)
    print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=30))
    
    for _ in range(10):
        with torch.no_grad():
            out_ids = model(input_ids)
    torch.cuda.synchronize()
    
    n_iter = 100
    start_time = time.perf_counter()
    for _ in range(n_iter):
        with torch.no_grad():
            out_ids = model(input_ids)
    torch.cuda.synchronize()
    end_time = time.perf_counter()
    avg_time = (end_time - start_time) / n_iter
    print(f"[INFO] Average inference time: {avg_time:.6f} seconds")
    
    measure_power(model, input_ids, n_warmup=10, n_iterations=n_iter)
    
    
    # # ================================================================
    # # 4. Perplexity evaluation on Wikitext-103
    # # ================================================================
    # samples = load_wikitext_single_text(dataset_name=EVALUATION_DATASET, split="validation")

    # ppl = compute_ppl_single_text(model,
    #                             evaluation_tokenizer, 
    #                             samples,
    #                             context_size=PPL_CONTEXT_TOKENS,
    #                             stride=PPL_STRIDE)
    # print(f"\nPPL (BF16): {ppl} \n")
    # print(f"Model Information: ")
    # print(f"Model: Qwen3-{CHOOSE_MODEL}")
    # print(f"Context size: {PPL_CONTEXT_TOKENS}")
    # print(f"Data used for PPL evaluation: {EVALUATION_DATASET}")
    
    # # ================================================================
    # # 5. ARC-Easy evaluation
    # # ================================================================
    # NUM_ARC_SAMPLES = None  # Use None for the complete test set
    # # DATASET_ARC = "ARC-Easy"  # Options: "ARC-Easy", "ARC-Challenge"
    # list_data_set_arc = ["ARC-Easy", "ARC-Challenge"]
    # for DATASET_ARC in list_data_set_arc:
    #     print(f"[INFO] Start {DATASET_ARC} Evaluation... \n")
        
    #     arc_result = evaluate_arc(
    #         model=model,
    #         tokenizer=evaluation_tokenizer,
    #         device=device,
    #         subset=DATASET_ARC,
    #         max_samples=NUM_ARC_SAMPLES,  # Use None for the complete test set
    #     )
    #     print(f"\n{DATASET_ARC} results")
    #     print(f"Model: Qwen3-{CHOOSE_MODEL}")
    #     print(f"Number of questions: {arc_result['num_samples']}")
    #     print(f"Accuracy:            {arc_result['acc'] * 100:.2f}%")
    #     print(f"Normalized accuracy: {arc_result['acc_norm'] * 100:.2f}%")
    
    # # ================================================================
    # # 7. PIQA evaluation
    # # ================================================================
    # NUM_PIQA_SAMPLES = None  # None uses the complete validation set
    # print("[INFO] Start PIQA Evaluation...\n")

    # piqa_result = evaluate_piqa(
    #     model=model,
    #     tokenizer=evaluation_tokenizer,
    #     device=device,
    #     max_samples=NUM_PIQA_SAMPLES,
    # )

    # print("\nPIQA results")
    # print(f"Model: Qwen3-{CHOOSE_MODEL}")
    # print(f"Number of questions: {piqa_result['num_samples']}")
    # print(f"Accuracy:            {piqa_result['acc'] * 100:.2f}%")
    # print(f"Normalized accuracy: {piqa_result['acc_norm'] * 100:.2f}%")