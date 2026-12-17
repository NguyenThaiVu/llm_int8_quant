"""Synthetic inputs, standalone CUDA benchmark, and download-free CPU tests."""
import torch

from config import DEVICE, DTYPE, DIT_CONFIG
from model import DiTModel
from pipeline import denoise
from vae import unpack_latents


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
