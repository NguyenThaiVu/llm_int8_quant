"""End-to-end image generation with an explicit, custom DiT denoising loop."""
import time
from pathlib import Path
import torch

from config import (DEVICE, DTYPE, DIT_CONFIG, REPO_ID, CACHE_DIR, USE_SDPA,
                    COMPONENTS_REPO, COMPONENTS_REVISION, USE_TORCH_COMPILER)
from weights import load_pretrained
from text_encoder import make_prompt, encode_prompt
from vae import decode_image
from utils import release_gpu

from diffusers import AutoencoderKLFlux2, FlowMatchEulerDiscreteScheduler
from diffusers.pipelines.ideogram4.pipeline_ideogram4 import (
        _logit_normal_sigmas, _resolution_aware_mu,
    )

# Reference: Diffusers v0.39.0 Ideogram4 pipeline and fal Instant model card.
# https://huggingface.co/fal/ideogram-v4-instant
# https://github.com/huggingface/diffusers/blob/v0.39.0/src/diffusers/pipelines/ideogram4/pipeline_ideogram4.py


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


@torch.inference_mode()
def generate_image(prompt, height=1024, width=1024, seed=42,
                   output="output.png", use_sdpa=USE_SDPA, steps=8):
    """Encode -> load custom DiT -> denoise -> VAE decode -> save PNG."""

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
    if USE_TORCH_COMPILER:
        model = torch.compile(model)
        print("DiT compiled with torch.compile()")
    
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
