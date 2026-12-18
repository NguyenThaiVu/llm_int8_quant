import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
from tqdm import tqdm
import json
import torch
import torch.nn as nn
from safetensors.torch import load_file
from huggingface_hub import hf_hub_download
import time

from utils_tokenizer import Qwen3Tokenizer
from config import get_model_config, load_weights_into_qwen
from utils_model import *
from utils_generation import *
from utils_evaluation import *
from utils_model_quan import TransformerBlock_Quant
from utils_power import *
    
# Select which model to use via the following flag; only one can be True
USE_BASE_MODEL = True
USE_REASONING_MODEL = False
USE_INSTRUCT_MODEL = False
if (USE_BASE_MODEL + USE_REASONING_MODEL + USE_INSTRUCT_MODEL) != 1:
    raise AttributeError("Only one of the options above can be True.")

CHOOSE_MODEL = "14B"  # Options: "4B", "8B", "14B"

MAX_NEW_TOKENS = PPL_CONTEXT_TOKENS = 2048  # Options: 2048, 4096, 8192
EVALUATION_DATASET = "wikitext-103"  # Options: "wikitext-2", "wikitext-103"
PPL_STRIDE = PPL_CONTEXT_TOKENS // 2
USE_COMPILE = True  # Use torch.compile to speed up inference
USE_FLASH_ATTENTION = True  # Use flash attention for faster inference
USE_CUDA_GRAPH = True  # Capture only the fixed-shape prefill benchmark
RUN_GENERATION = True  # Set False to skip generation when benchmarking

print(f"[INFO] Using model: Qwen3-{CHOOSE_MODEL}. With Context size: {PPL_CONTEXT_TOKENS}.\
    Compile: {USE_COMPILE}. Flash attention: {USE_FLASH_ATTENTION}.\n")

class Qwen3Model_Quant(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"], dtype=cfg["dtype"])

        self.trf_blocks = nn.ModuleList(
            [TransformerBlock_Quant(cfg, use_flash_attention=USE_FLASH_ATTENTION) for i in range(cfg["n_layers"])]
        )
        
        self.final_norm = RMSNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False, dtype=cfg["dtype"])

        self.cfg = cfg


    def forward(self, in_idx):
        tok_embeds = self.tok_emb(in_idx)
        x = tok_embeds
        
        for block in self.trf_blocks:
            x = block(x)
        
        x = self.final_norm(x)
        logits = self.out_head(x.to(self.cfg["dtype"]))
        return logits
    
    def finish_calibration(self):
        for block in self.trf_blocks:
            block.finish_calibration()
    

class FixedShapeGraph(nn.Module):
    """Replay the entire calibrated model for one fixed input shape.

    Captured output storage is overwritten by every forward call.
    Use the static_input directly in fixed-input benchmarks to avoid a copy.
    """
    @torch.no_grad()
    def __init__(self, model, example, warmup=10):
        super().__init__()
        if not example.is_cuda:
            raise ValueError("CUDA Graph requires CUDA input")

        self.model = model
        self.static_input = example.detach().clone().contiguous()
        device = self.static_input.device

        with torch.cuda.device(device):
            # Warm up all compiled regions, library handles, and custom
            # kernels on a side stream before starting stream capture.
            stream = torch.cuda.Stream(device=device)
            current = torch.cuda.current_stream(device)
            stream.wait_stream(current)

            with torch.cuda.stream(stream):
                for _ in range(max(3, warmup)):
                    model(self.static_input)

            current.wait_stream(stream)
            torch.cuda.synchronize(device)

            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.static_output = model(self.static_input)

    @torch.no_grad()
    def forward(self, input_ids):
        if (input_ids.shape != self.static_input.shape
                or input_ids.dtype != self.static_input.dtype
                or input_ids.device != self.static_input.device):
            raise ValueError("Graph input must match captured shape, dtype, and device")

        # New prompt of the same length: copy data into captured storage.
        # Fixed-input benchmark passes self.static_input, avoiding this copy.
        if input_ids is not self.static_input:
            self.static_input.copy_(input_ids)

        self.graph.replay()
        return self.static_output


@torch.no_grad()
def benchmark_forward(fn, input_ids, label, warmup=10, n_iter=100):
    """Time repeated asynchronous launches followed by one synchronization."""
    device = input_ids.device

    for _ in range(warmup):
        fn(input_ids)
    torch.cuda.synchronize(device)

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    start_wall = time.perf_counter()
    start.record()
    for _ in range(n_iter):
        fn(input_ids)
    end.record()
    torch.cuda.synchronize(device)
    wall_ms = (time.perf_counter() - start_wall) * 1000.0 / n_iter
    event_ms = start.elapsed_time(end) / n_iter

    print(f"[{label}] Wall latency: {wall_ms:.6f} ms")
    print(f"[{label}] CUDA-event latency: {event_ms:.6f} ms")
    return wall_ms, event_ms


if __name__ == "__main__":
    
    QWEN3_CONFIG = get_model_config(CHOOSE_MODEL)
    model = Qwen3Model_Quant(QWEN3_CONFIG)

    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    print(f"Using device: {device}")
    model.to(device);

    # =================================================================
    # 1. Load model weights 
    # =================================================================
    # Change this path to your desired folder to store model weights
    MODEL_HUD_FOLDER_1 = "/sciclone/home/tnguyen10/Desktop/LLM_Quantization/model/"
    MODEL_HUD_FOLDER_2 = "/scratch/tnguyen10/"
    if os.path.exists(MODEL_HUD_FOLDER_1):
        MODEL_HUD_FOLDER = MODEL_HUD_FOLDER_1
    elif os.path.exists(MODEL_HUD_FOLDER_2):
        MODEL_HUD_FOLDER = MODEL_HUD_FOLDER_2
    else:
        raise ValueError("Please update the MODEL_HUD_FOLDER.")
    
    if (USE_REASONING_MODEL == True) or (USE_INSTRUCT_MODEL == True):
        repo_id = f"Qwen3-{CHOOSE_MODEL}"
    else:
        repo_id = f"Qwen3-{CHOOSE_MODEL}-Base"
    print(f"[INFO] Loading model weights from repo: {repo_id} \n")
        
    local_dir = os.path.join(MODEL_HUD_FOLDER, repo_id)
    if not os.path.isdir(local_dir):
        raise FileNotFoundError(f"Model folder does not exist: {local_dir}")
    else:
        print(f"[INFO] Loading model weights from disk: {local_dir} \n")

    if CHOOSE_MODEL == "0.6B":
        weights_file = os.path.join(local_dir, "model.safetensors")
        if not os.path.isfile(weights_file):
            raise FileNotFoundError(f"Missing weights file: {weights_file}")
        else:
            weights_dict = load_file(weights_file)
    else:
        index_path = os.path.join(local_dir, "model.safetensors.index.json")
        if not os.path.isfile(index_path):
            raise FileNotFoundError(f"Missing index file: {index_path}")

        with open(index_path, "r") as f:
            index = json.load(f)

        weights_dict = {}

        shard_files = sorted(set(index["weight_map"].values()))

        for filename in shard_files:
            shard_path = os.path.join(local_dir, filename)

            if not os.path.isfile(shard_path):
                raise FileNotFoundError(f"Missing shard file: {shard_path}")

            shard = load_file(shard_path)
            weights_dict.update(shard)

    load_weights_into_qwen(model, QWEN3_CONFIG, weights_dict)
    model.to(device)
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
        print(f"[INFO] To avoid chat template, we have a separate tokenizer for evaluation PPL, ARC, PIQA.\n")
    else:
        tokenizer = Qwen3Tokenizer(
            tokenizer_file_path=tokenizer_file_path,
            repo_id=repo_id,
            apply_chat_template=False,
            add_generation_prompt=False,
            add_thinking=False)
        evaluation_tokenizer = tokenizer

    # ================================================================
    # 3. Quantization Calibration
    # ================================================================
    print("\nCollecting calibration for quantization...")
    calibrate_samples = load_wikitext_single_text(dataset_name=EVALUATION_DATASET,\
                                            split="train", n=1_000)
    calibrate_tokens = evaluation_tokenizer.encode(calibrate_samples)
    
    print(f"[INFO] Load calibration with {len(calibrate_tokens)} tokens.")
            
    for i in tqdm(range(0, len(calibrate_tokens) - PPL_CONTEXT_TOKENS + 1, PPL_STRIDE)):
        chunk_tokens = calibrate_tokens[i:i + PPL_CONTEXT_TOKENS]

        input_ids = torch.tensor(chunk_tokens, dtype=torch.long, device=device)

        with torch.no_grad():
            _ = model(input_ids)
            
    model.finish_calibration()
    print(f"[INFO] Finished calibration.")
    
    model.eval()
    if USE_COMPILE == True:
        # Disable Inductor-managed CUDA graphs for both benchmark modes;
        # the graph experiment captures the whole compiled forward explicitly.
        model = torch.compile(model, options={"triton.cudagraphs": False})
        print(f"[INFO] Model compiled successfully. Start evaluation... \n")
    else:
        print(f"\n[INFO] Not using torch.compile. Start evaluation... \n")

    # ========================================================================
    # 4. Quantization Generation
    # ========================================================================
    print("\n===== Generated text after quantization: =====\n")
    
    # en = """
    # Last summer, my family visited a small village near the mountains. 
    # We spent three days exploring the area, trying local food, and meeting friendly people. 
    # Although the weather was sometimes rainy, we really enjoyed our trip.
    # """
    
    # input_article = """
    # In 2025, the city of Paris introduced 50 kilometers of new bicycle lanes to encourage sustainable transportation.
    # Following the expansion, bicycle usage increased by 30%, while car traffic in the city center decreased by 12%.
    # However, some residents expressed concerns about reduced parking spaces.
    # """
    
    # list_prompts = [f"Translate the following English text to French: {en}", \
    #         "Which country has a capital city named Paris?",\
    #         f"Summarize the article {input_article} in 1 sentence and extract important information into JSON format.",\
    #         "Describe the Vietnames culture in detail."]
    list_prompts = ["Describe the Vietnamese culture in briefly."]

    if RUN_GENERATION:
        for idx, prompt in enumerate(list_prompts):
            input_token_ids = tokenizer.encode(prompt)
            input_token_ids_tensor = torch.tensor(input_token_ids, device=device)

            generated_text = func_generate_text(
                model=model,
                token_ids=input_token_ids_tensor,
                max_new_tokens=MAX_NEW_TOKENS,
                eos_token_id=tokenizer.eos_token_id
            )

            response = get_clean_generated_text(generated_text, tokenizer)
            print(f"{idx}. Generated response: {response} \n")
        
    # ================================================================
    # 5. Measure latency
    # ================================================================
    samples = load_wikitext_single_text(dataset_name=EVALUATION_DATASET, split="validation")
    samples = evaluation_tokenizer.encode(samples)
    chunk_tokens = samples[0:PPL_CONTEXT_TOKENS]
    input_ids = torch.tensor(chunk_tokens, dtype=torch.long, device=device)
    print(f"[INFO] Input tokens: {input_ids.shape}")

    if not input_ids.is_cuda:
        raise RuntimeError("This benchmark requires a CUDA GPU.")

    # Warm up the compiled forward for this exact prompt length.
    with torch.no_grad():
        for _ in range(3):
            out_ids = model(input_ids)
        print(f"[INFO] Output tokens: {out_ids.shape}")
        # Retain only a sampled set of logits to check graph correctness;
        # retaining the full vocabulary logits increases graph memory pressure.
        sample_step = max(1, out_ids.shape[0] // 8)
        reference_sample = out_ids[::sample_step].detach().clone()
        del out_ids
    torch.cuda.synchronize(input_ids.device)

    # Preserve the original profiler for the ordinary compiled forward.
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ],
        record_shapes=True,
        profile_memory=True,
        with_stack=True,
    ) as prof:
        with torch.no_grad():
            model(input_ids)
    print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=30))

    n_iter = 100
    n_warmup = 10

    print("\n[INFO] Benchmark: ordinary forward")
    normal_ms, normal_event_ms = benchmark_forward(
        model, input_ids, "Normal", warmup=n_warmup, n_iter=n_iter
    )
    measure_power(model, input_ids, n_warmup=n_warmup, n_iterations=n_iter)

    if USE_CUDA_GRAPH:
        print("\n[INFO] Capturing fixed-shape CUDA Graph...")
        graph_model = FixedShapeGraph(model, input_ids, warmup=n_warmup)

        # Replay once and verify representative output rows.
        with torch.no_grad():
            out_graph = graph_model(graph_model.static_input)
            torch.testing.assert_close(
                out_graph[::sample_step], reference_sample
            )
        del reference_sample, out_graph
        torch.cuda.synchronize(input_ids.device)
        print("[INFO] Sampled CUDA Graph logits match the ordinary forward.")

        print("\n[INFO] Benchmark: CUDA Graph replay")
        graph_ms, graph_event_ms = benchmark_forward(
            graph_model, graph_model.static_input, "Graph",
            warmup=n_warmup, n_iter=n_iter,
        )
        print(f"[INFO] Wall latency speedup: {normal_ms / graph_ms:.4f}x")
        print(f"[INFO] Event latency speedup: {normal_event_ms / graph_event_ms:.4f}x")
        print(f"[INFO] Wall latency reduction: {normal_ms - graph_ms:.4f} ms")

        # Same iterations and warmup as normal inference, without input copy.
        measure_power(
            graph_model, graph_model.static_input,
            n_warmup=n_warmup, n_iterations=n_iter,
        )
        # Release graph-private allocations before any future quality evaluation.
        del graph_model
    else:
        del reference_sample

    # # # ================================================================
    # # # 5. PPL evaluation
    # # # ================================================================
    # samples = load_wikitext_single_text(dataset_name=EVALUATION_DATASET, split="validation")
    # ppl = compute_ppl_single_text(model,
    #                             evaluation_tokenizer,
    #                             samples,
    #                             context_size=PPL_CONTEXT_TOKENS,
    #                             stride=PPL_STRIDE)
    # print(f"\nPPL: {ppl}")
    # print(f"Model Information: ")
    # print(f"Model: Qwen3-{CHOOSE_MODEL}")
    # print(f"Context size: {PPL_CONTEXT_TOKENS}")
    # print(f"Dataset evaluation: {EVALUATION_DATASET}")
    
    # # ================================================================
    # # 6. ARC-Easy evaluation
    # # ================================================================
    # NUM_ARC_SAMPLES = None  # Use None for the complete test set
    # list_data_set_arc = ["ARC-Easy", "ARC-Challenge"]
    # for DATASET_ARC in list_data_set_arc:
    #     print(f"\n[INFO] Start {DATASET_ARC} Evaluation...")
        
    #     arc_result = evaluate_arc(
    #         model=model,
    #         tokenizer=evaluation_tokenizer,
    #         device=device,
    #         subset=DATASET_ARC,
    #         max_samples=NUM_ARC_SAMPLES
    #     )
    #     print(f"{DATASET_ARC} results")
    #     print(f"Model: Qwen3-{CHOOSE_MODEL}")
    #     print(f"Number of questions: {arc_result['num_samples']}")
    #     print(f"Accuracy:            {arc_result['acc'] * 100:.2f}%")
    #     print(f"Normalized accuracy: {arc_result['acc_norm'] * 100:.2f}% \n")
    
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