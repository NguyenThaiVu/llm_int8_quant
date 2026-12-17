"""Shared GPU memory management."""
import gc
import torch


def release_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
