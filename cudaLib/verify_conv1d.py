"""
In this script, we verify the correctness, latency, and energy
consumption of the depthwise causal Conv1D implementation:
- PyTorch (BF16).
- Our Kernel (W8A8O8).
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import torch
import torch.nn.functional as F
from torch import nn

from utils_quant import quantize_row_int8_symmetric_nd, measure_time
from utils_power import measure_power
import gemm_cutlass

class CausalConv1d(nn.Module):
    def __init__(self, C, K):
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels=C,
            out_channels=C,
            kernel_size=K,
            groups=C,
            padding=K - 1,
            bias=False
        )

    def forward(self, X):
        L = X.shape[1]
        Y = self.conv(X.transpose(1, 2))[..., :L]
        Y = F.silu(Y)
        return Y.transpose(1, 2).contiguous()


if __name__ == "__main__":
    device = "cuda"
    dtype = torch.bfloat16

    B = 1
    L = 2048
    C = 8192
    K = 4

    X = torch.randn((B, L, C), device=device, dtype=dtype)

    # 1. PyTorch Conv1D
    conv1d = CausalConv1d(C, K).to(device=device, dtype=dtype)
    W = conv1d.conv.weight.detach()  # [C, 1, K]
    conv1d.eval()
    conv1d = torch.compile(conv1d)

    Y = conv1d(X)

    time_torch = measure_time(conv1d, X)
    print(f"PyTorch Conv1D time: {time_torch:.6f} ms")
    power_torch = measure_power(conv1d, X, n_iterations=10_000)

    # 2. Our Kernel Conv1D
    X_i8, scale_X = quantize_row_int8_symmetric_nd(X)

    W_i8, scale_W = quantize_row_int8_symmetric_nd(W.squeeze(1))
    W_i8 = W_i8.T.contiguous()  # [K, C]

    args = (
        X_i8.contiguous(),
        scale_X,
        W_i8,
        scale_W,
        True,   # fuse_silu
        None,   # history
        None,   # history_scale
        -1      # split_mode
    )

    our_time = measure_time(gemm_cutlass.func_conv_i8, *args)
    print(f"Our Kernel Conv1D time: {our_time:.6f} ms")

    power_our = measure_power(gemm_cutlass.func_conv_i8, *args, n_iterations=10_000)
    print(f"Our Kernel Conv1D energy: {power_our:.6f} mJ")

    # 3. Correctness
    Y_i8, scale_Y = gemm_cutlass.func_conv_i8(*args)
    Y_deq = Y_i8.float() * scale_Y.unsqueeze(-1)

    max_diff = (Y.float() - Y_deq).abs().max().item()
    mse = ((Y.float() - Y_deq) ** 2).mean().item()
    nrmse = (Y.float() - Y_deq).norm() / Y.float().norm() * 100

    print(f"Max difference: {max_diff:.6f}")
    print(f"MSE: {mse:.6f}")
    print(f"NRMSE: {nrmse:.4f}%")

    print(f"Speedup: {time_torch / our_time:.4f}x")
    print(f"Energy saving: {(1 - power_our / power_torch) * 100:.2f}%")