import math
import json
import time
import sys
import os
import socket
import argparse
import gc

from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


DTYPE = torch.bfloat16 if DEVICE.type == "cuda" else torch.float32
REPO_ID = "fal/ideogram-v4-instant"
CACHE_DIR = None  # e.g. "/scratch/your_username/hf_cache"
USE_SDPA = False  # False exposes Softmax; True uses PyTorch SDPA
COMPONENTS_REPO = "ideogram-ai/ideogram-4-nf4-diffusers"
COMPONENTS_REVISION = "1874bc70267ba2c823a7239e1d70dd308c8d64dc"

DIT_CONFIG = dict(emb_dim=4608, hidden_dim=12288, n_layers=34,
                  n_heads=18, head_dim=256, adaln_dim=512,
                  in_channels=128, llm_features_dim=53248,
                  rope_theta=5_000_000, mrope_section=(24,20,20),
                  norm_eps=1e-5)

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        # Explicit FP32 reduction; cast back to activation dtype.
        xf = x.float()
        return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.eps)
                * self.weight.float()).to(x.dtype)

class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d, h = cfg['emb_dim'], cfg['hidden_dim']
        self.w1 = nn.Linear(d, h, bias=False)
        self.w2 = nn.Linear(h, d, bias=False)
        self.w3 = nn.Linear(d, h, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))
    
    
    
def compute_rope_params(position_ids, head_dim, theta, sections):
    # Positions are (B, L, 3); keep positions/frequencies in FP32.
    with torch.autocast(device_type=position_ids.device.type, enabled=False):
        inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2,
                                      device=position_ids.device, dtype=torch.float32) / head_dim))
        phases = position_ids.float().unsqueeze(-1) * inv  # B,L,3,D/2
        freq = phases[:, :, 0, :].clone()
        for axis in (1, 2):
            idx = torch.arange(axis, sections[axis]*3, 3, device=freq.device)
            freq[..., idx] = phases[:, :, axis, idx]
        freq = torch.cat((freq, freq), dim=-1)
        return freq.cos(), freq.sin()

def apply_rope(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return x * cos[:, None] + torch.cat((-b, a), dim=-1) * sin[:, None]

class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg['emb_dim']
        self.n_heads, self.head_dim = cfg['n_heads'], cfg['head_dim']
        assert d == self.n_heads * self.head_dim
        self.to_q = nn.Linear(d, d, bias=False)
        self.to_k = nn.Linear(d, d, bias=False)
        self.to_v = nn.Linear(d, d, bias=False)
        self.norm_q = RMSNorm(self.head_dim, eps=1e-5)
        self.norm_k = RMSNorm(self.head_dim, eps=1e-5)
        # Match the pretrained Diffusers state_dict names.
        self.to_out = nn.ModuleList([nn.Linear(d, d, bias=False), nn.Dropout(0)])

    def forward(self, x, mask, cos, sin, use_sdpa=False):
        b, l, d = x.shape
        def heads(t):
            return t.reshape(b, l, self.n_heads, self.head_dim).transpose(1, 2)
        q = apply_rope(self.norm_q(heads(self.to_q(x))), cos, sin)
        k = apply_rope(self.norm_k(heads(self.to_k(x))), cos, sin)
        v = heads(self.to_v(x))
        if use_sdpa:
            context = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                                     dropout_p=0., is_causal=False)
        else:
            scores = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
            if mask is not None:
                scores = scores.masked_fill(~mask, float('-inf'))
            probs = torch.softmax(scores, dim=-1, dtype=torch.float32).to(v.dtype)
            context = probs @ v
        return self.to_out[0](context.transpose(1, 2).reshape(b, l, d))
    
    
class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d, eps = cfg['emb_dim'], cfg['norm_eps']
        self.attention = Attention(cfg)
        self.feed_forward = FeedForward(cfg)
        self.attention_norm1 = RMSNorm(d, eps)
        self.attention_norm2 = RMSNorm(d, eps)
        self.ffn_norm1 = RMSNorm(d, eps)
        self.ffn_norm2 = RMSNorm(d, eps)
        self.adaln_modulation = nn.Linear(cfg['adaln_dim'], 4*d)

    def forward(self, x, mask, cos, sin, cond, use_sdpa=False):
        sa, ga, sf, gf = self.adaln_modulation(cond).chunk(4, dim=-1)
        a = self.attention(self.attention_norm1(x) * (1 + sa),
                           mask, cos, sin, use_sdpa)
        x = x + ga.tanh() * self.attention_norm2(a)
        f = self.feed_forward(self.ffn_norm1(x) * (1 + sf))
        return x + gf.tanh() * self.ffn_norm2(f)

class TimestepEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.mlp_in = nn.Linear(dim, dim)
        self.mlp_out = nn.Linear(dim, dim)

    def forward(self, t):
        half = self.dim // 2
        f = torch.exp(torch.arange(half, device=t.device, dtype=torch.float32)
                      * (-math.log(1e4) / (half - 1)))
        phase = t.float().unsqueeze(-1) * 1e4 * f
        emb = torch.cat((phase.sin(), phase.cos()), dim=-1)
        if self.dim % 2:
            emb = F.pad(emb, (0, 1))
        return self.mlp_out(F.silu(self.mlp_in(emb.to(self.mlp_in.weight.dtype))))

class FinalLayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg['emb_dim']
        self.norm_final = nn.LayerNorm(d, eps=1e-6, elementwise_affine=False)
        self.linear = nn.Linear(d, cfg['in_channels'])
        self.adaln_modulation = nn.Linear(cfg['adaln_dim'], d)

    def forward(self, x, cond):
        return self.linear(self.norm_final(x) * (1 + self.adaln_modulation(F.silu(cond))))
    
    
class DiTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg.copy()
        d = cfg['emb_dim']
        self.input_proj = nn.Linear(cfg['in_channels'], d)
        self.llm_cond_norm = RMSNorm(cfg['llm_features_dim'], eps=1e-6)
        self.llm_cond_proj = nn.Linear(cfg['llm_features_dim'], d)
        self.t_embedding = TimestepEmbedding(d)
        self.adaln_proj = nn.Linear(d, cfg['adaln_dim'])
        self.embed_image_indicator = nn.Embedding(2, d)
        self.layers = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg['n_layers'])])
        self.final_layer = FinalLayer(cfg)

    def forward(self, hidden_states, timestep, encoder_hidden_states,
                position_ids, segment_ids, indicator, use_sdpa=False):
        dtype = self.input_proj.weight.dtype
        x = hidden_states.to(dtype)
        txt = encoder_hidden_states.to(dtype)
        image = (indicator == 2).unsqueeze(-1)
        text = (indicator == 3).unsqueeze(-1)
        x = self.input_proj(x * image) * image
        txt = self.llm_cond_proj(self.llm_cond_norm(txt * text)) * text
        x = x + txt + self.embed_image_indicator(image.squeeze(-1).long())
        cond = self.t_embedding(timestep)
        if timestep.ndim == 1:
            cond = cond.unsqueeze(1)
        cond = F.silu(self.adaln_proj(cond))
        cos, sin = compute_rope_params(position_ids, self.cfg['head_dim'],
                                      self.cfg['rope_theta'], self.cfg['mrope_section'])
        cos, sin = cos.to(dtype), sin.to(dtype)
        # True means attend. None means one unpadded sequence per batch item.
        mask = None if segment_ids is None else (
            segment_ids[:, None, :, None] == segment_ids[:, None, None, :])
        for block in self.layers:
            x = block(x, mask, cos, sin, cond, use_sdpa)
        return self.final_layer(x, cond)
    
    
def load_pretrained(cfg, repo_id, device, dtype, cache_dir=None):
    from huggingface_hub import snapshot_download
    from safetensors import safe_open

    root = Path(snapshot_download(repo_id, cache_dir=cache_dir,
                                  allow_patterns=['transformer/*'])) / 'transformer'
    checkpoint_cfg = json.loads((root / 'config.json').read_text())
    mapping = {'num_layers': 'n_layers', 'num_attention_heads': 'n_heads',
               'attention_head_dim': 'head_dim', 'intermediate_size': 'hidden_dim',
               'in_channels': 'in_channels', 'llm_features_dim': 'llm_features_dim',
               'adaln_dim': 'adaln_dim', 'rope_theta': 'rope_theta',
               'mrope_section': 'mrope_section', 'norm_eps': 'norm_eps'}
    for k, v in mapping.items():
        if k in checkpoint_cfg:
            expected = cfg[v]
            actual = checkpoint_cfg[k]
            if isinstance(expected, tuple):
                actual = tuple(actual)
            if actual != expected:
                raise ValueError(f'Config mismatch: {k}: {actual} != {expected}')

    with torch.device('meta'):
        model = DiTModel(cfg)
    expected = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    index = json.loads((root / 'diffusion_pytorch_model.safetensors.index.json').read_text())
    weight_map = index['weight_map']
    if set(weight_map) != set(expected):
        raise ValueError(f'Missing: {set(expected)-set(weight_map)}; extra: {set(weight_map)-set(expected)}')
    loaded = set()
    for shard in sorted(set(weight_map.values())):
        tensors = {}
        with safe_open(root / shard, framework='pt', device='cpu') as f:
            for key in f.keys():
                tensor = f.get_tensor(key)
                if key not in expected or tuple(tensor.shape) != expected[key]:
                    raise ValueError(f'Unexpected key or shape: {key}: {tensor.shape}')
                if tensor.dtype != torch.bfloat16:
                    raise ValueError(f'Expected BF16 checkpoint, got {tensor.dtype}: {key}')
                tensors[key] = tensor.to(device=device, dtype=dtype)
        model.load_state_dict(tensors, strict=False, assign=True)
        loaded.update(tensors)
        del tensors
    assert loaded == set(expected)
    assert all(not p.is_meta for p in model.parameters())
    return model.eval().requires_grad_(False)


def make_inputs(cfg, batch=1, text_tokens=128, grid_h=64, grid_w=64,
                device=DEVICE, dtype=DTYPE):
    # 1024 x 1024 image -> 64 x 64 packed latent tokens for this VAE/patch setup.
    # The synthetic text features do NOT encode an actual prompt.
    image_tokens = grid_h * grid_w
    length = text_tokens + image_tokens
    x = torch.zeros(batch, length, cfg['in_channels'], device=device, dtype=dtype)
    x[:, text_tokens:] = torch.randn_like(x[:, text_tokens:])
    txt = torch.zeros(batch, length, cfg['llm_features_dim'], device=device, dtype=dtype)
    txt[:, :text_tokens] = torch.randn_like(txt[:, :text_tokens])
    pos = torch.zeros(batch, length, 3, device=device, dtype=torch.long)
    pos[:, :text_tokens] = torch.arange(text_tokens, device=device)[None, :, None]
    yy, xx = torch.meshgrid(torch.arange(grid_h, device=device),
                           torch.arange(grid_w, device=device), indexing='ij')
    # Representative spatial positions; not a full reproduction of prompt packing.
    pos[:, text_tokens:, 0] = 65536
    pos[:, text_tokens:, 1] = yy.flatten() + 65536
    pos[:, text_tokens:, 2] = xx.flatten() + 65536
    indicator = torch.full((batch, length), 2, device=device, dtype=torch.long)
    indicator[:, :text_tokens] = 3
    return dict(hidden_states=x, timestep=torch.full((batch,), 0.5, device=device),
                encoder_hidden_states=txt, position_ids=pos,
                segment_ids=None, indicator=indicator)

# -----------------------------------------------------------------------------
# End-to-end text-to-image inference. DiT above stays a plain PyTorch model.
# Reference: Diffusers v0.39.0 Ideogram4 pipeline and fal Instant model card.
# https://huggingface.co/fal/ideogram-v4-instant
# https://github.com/huggingface/diffusers/blob/v0.39.0/src/diffusers/pipelines/ideogram4/pipeline_ideogram4.py
# -----------------------------------------------------------------------------

DEFAULT_PROMPT = "A red fox sitting in a snowy pine forest, cinematic natural light."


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


def release_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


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


@torch.inference_mode()
def denoise(model, scheduler, conditioning, n_text, latents, use_sdpa=False):
    """Run only our custom DiT. Latents and scheduler arithmetic remain FP32."""
    device = latents.device
    dtype = next(model.parameters()).dtype
    padding = latents.new_zeros((latents.size(0), n_text, latents.size(-1)))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    total_start = time.perf_counter()
    for i, t in enumerate(scheduler.timesteps):
        # Scheduler time is noise -> data in reverse; model time is data progress.
        t_model = (1.0 - t.float() / scheduler.config.num_train_timesteps)
        t_model = t_model.expand(latents.size(0)).to(device=device, dtype=dtype)
        x = torch.cat([padding, latents], dim=1).to(dtype)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        prediction = model(hidden_states=x, timestep=t_model,
                           **conditioning, use_sdpa=use_sdpa)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = (time.perf_counter() - start) * 1000
        velocity = prediction[:, n_text:].float()
        # Model predicts the opposite sign from the scheduler's sigma-domain derivative.
        latents = scheduler.step(-velocity, t, latents, return_dict=False)[0].float()
        del prediction, velocity, x
        print(f"Step {i + 1}/{len(scheduler.timesteps)}: DiT {elapsed:.2f} ms")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    print(f"Denoising loop: {time.perf_counter() - total_start:.3f} s")
    if not torch.isfinite(latents).all().item():
        raise RuntimeError("Non-finite output latents")
    return latents


def unpack_latents(latents, grid_h, grid_w, patch=2):
    """Reverse Ideogram's packed-channel latent layout (B, L, 128)."""
    b, l, c = latents.shape
    if l != grid_h * grid_w or c % (patch * patch):
        raise ValueError(f"Unexpected packed latent shape: {latents.shape}")
    channels = c // (patch * patch)
    return (latents.reshape(b, grid_h, grid_w, patch, patch, channels)
            .permute(0, 5, 1, 3, 2, 4).contiguous()
            .reshape(b, channels, grid_h * patch, grid_w * patch))


@torch.inference_mode()
def decode_image(vae, latents, grid_h, grid_w):
    from diffusers.image_processor import VaeImageProcessor
    # The Flux2 VAE stores normalization statistics in packed-channel space.
    mean = vae.bn.running_mean.float().view(1, 1, -1).to(latents.device)
    var = vae.bn.running_var.float().view(1, 1, -1).to(latents.device)
    z = latents.float() * torch.sqrt(var + vae.config.batch_norm_eps) + mean
    z = unpack_latents(z, grid_h, grid_w)
    decoded = vae.decode(z.to(vae.dtype), return_dict=False)[0]
    return VaeImageProcessor().postprocess(decoded.float(), output_type="pil")[0]


@torch.inference_mode()
def generate_image(prompt=DEFAULT_PROMPT, height=1024, width=1024, seed=42,
                   output="output.png", use_sdpa=USE_SDPA, steps=8):
    """Encode -> load custom DiT -> denoise -> VAE decode -> save PNG."""
    from diffusers import AutoencoderKLFlux2, FlowMatchEulerDiscreteScheduler
    from diffusers.pipelines.ideogram4.pipeline_ideogram4 import (
        _logit_normal_sigmas, _resolution_aware_mu,
    )
    if DEVICE.type != "cuda":
        raise RuntimeError("Use a CUDA GPU to generate an image with the full model.")
    if steps <= 0 or height <= 0 or width <= 0:
        raise ValueError("Height, width and steps must be positive.")
    start = time.perf_counter()
    kw = dict(revision=COMPONENTS_REVISION, cache_dir=CACHE_DIR)
    # Read the VAE config before loading any weights to get the true spatial scale.
    vae_cfg = AutoencoderKLFlux2.load_config(COMPONENTS_REPO, subfolder="vae", **kw)
    patch = 2
    stride = 2 ** (len(vae_cfg["block_out_channels"]) - 1) * patch
    if height % stride or width % stride:
        raise ValueError(f"Height and width must be divisible by {stride}.")
    grid_h, grid_w = height // stride, width // stride
    caption = make_prompt(prompt)
    print("Encoding prompt:", caption)
    conditioning, n_text = encode_prompt(caption, grid_h, grid_w)
    print(f"Text tokens: {n_text}; image tokens: {grid_h * grid_w}")

    print("Loading custom BF16 DiT...")
    model = load_pretrained(DIT_CONFIG, REPO_ID, DEVICE, DTYPE, CACHE_DIR)
    print(f"DiT: {sum(p.numel() for p in model.parameters())/1e9:.3f}B parameters")
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        COMPONENTS_REPO, subfolder="scheduler", **kw
    )
    # The published Instant settings use mu=0, std=1.75 and 8 steps.
    mu = _resolution_aware_mu(height=height, width=width, base_mu=0.0)
    sigmas = _logit_normal_sigmas(steps, mu, std=1.75, device=DEVICE)
    scheduler.set_timesteps(sigmas=sigmas.tolist(), device=DEVICE)
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    latents = torch.randn((1, grid_h * grid_w, DIT_CONFIG["in_channels"]),
                          generator=generator, device=DEVICE, dtype=torch.float32)
    torch.cuda.reset_peak_memory_stats(DEVICE)
    latents = denoise(model, scheduler, conditioning, n_text, latents, use_sdpa)
    print(f"DiT stage peak allocated: {torch.cuda.max_memory_allocated(DEVICE)/2**30:.2f} GiB")
    del model, conditioning
    release_gpu()

    print("Loading VAE and decoding final latents...")
    vae = AutoencoderKLFlux2.from_pretrained(
        COMPONENTS_REPO, subfolder="vae", torch_dtype=DTYPE, **kw
    ).to(DEVICE).eval().requires_grad_(False)
    image = decode_image(vae, latents, grid_h, grid_w)
    if image.size != (width, height):
        raise RuntimeError(f"Unexpected image size: {image.size}")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output, format="PNG")
    print(f"Saved {output.resolve()} ({width} x {height}); total incl. loading: {time.perf_counter()-start:.2f} s")
    del vae, latents
    release_gpu()
    return image


@torch.inference_mode()
def benchmark(model, inputs, use_sdpa=False, warmup=3, repeat=10):
    """Original standalone DiT benchmark, available separately from image generation."""
    device = next(model.parameters()).device
    if device.type != "cuda":
        raise RuntimeError("CUDA benchmark requires a CUDA model.")
    with torch.cuda.device(device):
        for _ in range(warmup):
            output = model(**inputs, use_sdpa=use_sdpa)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(repeat):
            output = model(**inputs, use_sdpa=use_sdpa)
        end.record()
        end.synchronize()
        return output, start.elapsed_time(end)/repeat, torch.cuda.max_memory_allocated(device)/2**30


def smoke_test():
    """No downloads: test tiny transformer, denoising wiring and latent unpacking."""
    from types import SimpleNamespace
    tiny_cfg = dict(DIT_CONFIG, emb_dim=64, hidden_dim=128, n_layers=2,
                    n_heads=4, head_dim=16, adaln_dim=16, in_channels=8,
                    llm_features_dim=32, mrope_section=(2,2,2))
    torch.manual_seed(0)
    tiny = DiTModel(tiny_cfg).eval()
    inputs = make_inputs(tiny_cfg, text_tokens=4, grid_h=2, grid_w=3,
                         device=torch.device("cpu"), dtype=torch.float32)
    with torch.inference_mode():
        a = tiny(**inputs, use_sdpa=False)
        b = tiny(**inputs, use_sdpa=True)
        torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-5)
        assert a.shape == (1, 10, 8) and torch.isfinite(a).all()
        # Mock scheduler for shape, sign and timestep plumbing only.
        class TestScheduler:
            timesteps = torch.tensor([1000., 500.])
            config = SimpleNamespace(num_train_timesteps=1000)
            def step(self, v, t, z, return_dict=False):
                assert v.shape == z.shape and v.dtype == torch.float32
                return (z - 0.5 * v,)
        cond = {k: v for k, v in inputs.items() if k not in ("hidden_states", "timestep")}
        z = denoise(tiny, TestScheduler(), cond, 4, inputs["hidden_states"][:, 4:])
        assert z.shape == (1, 6, 8) and torch.isfinite(z).all()
        packed = torch.arange(48).reshape(1, 6, 8)
        unpacked = unpack_latents(packed, 2, 3)
        assert unpacked.shape == (1, 2, 4, 6)
        repacked = unpacked.reshape(1, 2, 2, 2, 3, 2).permute(0, 2, 4, 3, 5, 1).reshape_as(packed)
        torch.testing.assert_close(repacked, packed)
    with torch.device("meta"):
        skeleton = DiTModel(DIT_CONFIG)
    n = sum(p.numel() for p in skeleton.parameters())
    print(f"CPU smoke test passed; full DiT = {n:,} parameters ({n*2/2**30:.2f} GiB BF16).")


def main():
    parser = argparse.ArgumentParser(description="Ideogram 4 Instant with custom DiT")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--output", default="output.png")
    parser.add_argument("--sdpa", action="store_true", help="Use PyTorch SDPA instead of explicit Softmax")
    parser.add_argument("--smoke-test", action="store_true", help="CPU-only test; no weights downloaded")
    args = parser.parse_args()
    print(f"Host: {socket.gethostname()} | PyTorch: {torch.__version__} | CUDA: {torch.version.cuda}")
    if args.smoke_test:
        smoke_test()
    else:
        generate_image(args.prompt, args.height, args.width, args.seed,
                       args.output, args.sdpa, args.steps)


if __name__ == "__main__":
    main()
