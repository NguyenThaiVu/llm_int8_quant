import torch

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
DTYPE = torch.bfloat16 if DEVICE.type == "cuda" else torch.float32

if DEVICE.type != "cuda":
    raise RuntimeError("Can not find CUDA device. Please check!!!")

# ===========================================================================
# ======================== Hugging Face Hub settings ========================
REPO_ID = "fal/ideogram-v4-instant"
CACHE_DIR = None  # e.g. "/scratch/your_username/hf_cache"
USE_SDPA = False  # False exposes Softmax; True uses PyTorch SDPA
USE_TORCH_COMPILER = True  # True enables torch.compile(); False disables it
COMPONENTS_REPO = "ideogram-ai/ideogram-4-nf4-diffusers"
COMPONENTS_REVISION = "1874bc70267ba2c823a7239e1d70dd308c8d64dc"

DIT_CONFIG = dict(emb_dim=4608, hidden_dim=12288, n_layers=34,
                  n_heads=18, head_dim=256, adaln_dim=512,
                  in_channels=128, llm_features_dim=53248,
                  rope_theta=5_000_000, mrope_section=(24,20,20),
                  norm_eps=1e-5)

