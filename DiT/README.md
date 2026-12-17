# Ideogram 4 Instant — modular research implementation

Refactored from the supplied `Pasted text(4).txt`. The model math, parameter names, checkpoint IDs, precision, CLI flags, and denoising schedule are preserved. No new inference algorithm or multi-GPU support is introduced.

## Run

Use the existing environment in which the original script was being tested (PyTorch/CUDA, Diffusers, Transformers, Accelerate, Safetensors, Hugging Face Hub and Pillow). The script retains the same external APIs and gated checkpoints, so it needs the same package compatibility and Hugging Face access. No credentials are included.

```bash
python ideogram4_generate.py --smoke-test
python ideogram4_generate.py --prompt "A red fox in a snowy forest" --output fox.png
python ideogram4_generate.py --prompt "A red fox in a snowy forest" --output fox_sdpa.png --sdpa
```

Run from this directory, or use the path to the entry-point script. Default output is 1024 × 1024, 8 denoising steps, explicit Softmax, seed 42, and cuda:0. To change GPUs, set `CUDA_VISIBLE_DEVICES` before running. The implementation still uses one GPU.

## Files

- `config.py`: architecture and shared settings.
- `operators.py`: RMSNorm, SwiGLU FFN, RoPE, and attention (explicit Softmax or SDPA). Modify this for operator-level experiments.
- `model.py`: transformer block, timestep conditioning, final layer, and DiT backbone. Modify this for inter-operator fusion.
- `weights.py`: checkpoint loading and validation.
- `text_encoder.py`: JSON prompt, Qwen3-VL encoder, and conditioning packing.
- `pipeline.py`: explicit denoising loop and full generation orchestration.
- `vae.py`: latent unpacking and VAE decoding.
- `benchmark.py`: synthetic workload, CUDA timing, and CPU smoke test.
- `utils.py`: GPU memory release helper.
- `ideogram4_generate.py`: command-line entry point.

## Import directly from Python / Jupyter

```python
from pipeline import generate_image
image = generate_image(prompt="A red fox in a snowy forest", output="fox.png")
```

For isolated DiT experiments:

```python
from config import DIT_CONFIG, REPO_ID, DEVICE, DTYPE, CACHE_DIR
from weights import load_pretrained
from benchmark import make_inputs, benchmark

model = load_pretrained(DIT_CONFIG, REPO_ID, DEVICE, DTYPE, CACHE_DIR)
inputs = make_inputs(DIT_CONFIG, grid_h=32, grid_w=32)
out, latency_ms, peak_gib = benchmark(model, inputs, use_sdpa=False)
print(latency_ms, peak_gib)
```

Synthetic input features are not a meaningful text prompt. They are intended for performance measurements only. Full pretrained image generation has not been validated by this refactor; existing external-library compatibility and checkpoint-access requirements remain.
