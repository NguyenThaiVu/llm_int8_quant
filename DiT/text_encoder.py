"""Prompt formatting, pretrained Qwen3-VL encoding, and conditioning IDs."""
import json
from pathlib import Path
import torch
import torch.nn.functional as F

from config import DEVICE, DTYPE, DIT_CONFIG, COMPONENTS_REPO, COMPONENTS_REVISION, CACHE_DIR
from utils import release_gpu


def make_prompt(description):
    """Use a simple structured caption, or supply a complete JSON caption yourself."""
    if description.lstrip().startswith("{"):
        caption = json.loads(description)
        if not isinstance(caption, dict) or "high_level_description" not in caption:
            raise ValueError("Expected an Ideogram structured JSON caption.")
    else:
        # Minimal local caption; not the optional magic-prompt enhancement model.
        caption = {
            "high_level_description": description,
            "compositional_deconstruction": {
                "background": "A setting consistent with the scene described above.",
                "elements": [{"type": "object", "desc": description}],
            },
        }
    return json.dumps(caption, ensure_ascii=False, separators=(",", ":"))


@torch.inference_mode()
def encode_prompt(prompt, grid_h, grid_w, device=DEVICE, dtype=DTYPE):
    """Use official text-layer taps and position packing. Batch size = 1."""
    import transformers
    from transformers import AutoTokenizer
    from huggingface_hub import hf_hub_download
    from diffusers import Ideogram4Pipeline

    kw = dict(revision=COMPONENTS_REVISION, cache_dir=CACHE_DIR)
    index_path = hf_hub_download(COMPONENTS_REPO, "model_index.json", **kw)
    index = json.loads(Path(index_path).read_text())
    library, class_name = index["text_encoder"]
    if library != "transformers":
        raise RuntimeError(f"Unexpected text encoder library: {library}")
    # Load the actual class specified by the official component repository.
    encoder_cls = getattr(transformers, class_name)
    tokenizer = AutoTokenizer.from_pretrained(COMPONENTS_REPO, subfolder="tokenizer", **kw)
    text_encoder = encoder_cls.from_pretrained(
        COMPONENTS_REPO, subfolder="text_encoder", torch_dtype=dtype, **kw
    ).to(device).eval().requires_grad_(False)

    messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
    rendered = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    ids = tokenizer(rendered, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
    n_text = ids.size(1)
    if not 0 < n_text <= 2048:
        raise ValueError(f"Expected 1–2048 text tokens; got {n_text}.")
    # No left padding is needed for a single prompt.
    selected = Ideogram4Pipeline._get_text_encoder_hidden_states(
        text_encoder, ids, torch.ones_like(ids),
        torch.arange(n_text, device=device).unsqueeze(0)
    )
    # Important: interleave layer features within each hidden channel, as in Diffusers.
    features = torch.stack(selected, dim=-1).flatten(-2).to(dtype)
    assert features.shape == (1, n_text, DIT_CONFIG["llm_features_dim"]), features.shape
    pos, segments, indicator = Ideogram4Pipeline._prepare_ids(
        [n_text], grid_h, grid_w, n_text, device
    )
    # Release the 8B text encoder before loading the 9B transformer.
    del selected, text_encoder, ids
    release_gpu()
    features = F.pad(features, (0, 0, 0, grid_h * grid_w))
    return dict(encoder_hidden_states=features, position_ids=pos,
                segment_ids=segments, indicator=indicator), n_text
