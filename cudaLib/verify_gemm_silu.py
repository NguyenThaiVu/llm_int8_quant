import os 
import torch
from torch import nn
from utils_quant import *
from utils_power import measure_power
import custom_ops

class GEMM_SILU(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, w):
        y = torch.matmul(x, w.t())
        y = torch.nn.functional.silu(y)
        return y
    
class GEMM_i8_SILU(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x_i8, w_i8, scale_x, scale_w):
        y = custom_ops.w8a8_matmul(x_i8, w_i8, scale_x, scale_w)
        y = torch.nn.functional.silu(y)
        return y

if __name__ == "__main__":
    L = 4096
    d = 4096
    dtype = torch.bfloat16
    
    X = torch.randn((L, d), dtype=dtype, device="cuda")
    W = torch.randn((d, d), dtype=dtype, device="cuda")
    
    # 1. BF16 Torch GEMM + SiLU
    gemm_silu = GEMM_SILU().to(device="cuda", dtype=dtype)
    gemm_silu = torch.compile(gemm_silu)
    
    time_torch = measure_time(gemm_silu, X, W)
    print(f"PyTorch GEMM + SiLU time: {time_torch:.6f} ms")
    measure_power(gemm_silu, X, W, n_iterations=10_000)
    
    # 2. INT8 GEMM + SiLU
    x_i8, scale_x = quantize_row_int8_symmetric_nd(X)
    w_i8, scale_w = quantize_row_int8_symmetric_nd(W)
    
    int8_gemm_silu = GEMM_i8_SILU().to(device="cuda", dtype=dtype)
    int8_gemm_silu = torch.compile(int8_gemm_silu)
    
    int8_time = measure_time(int8_gemm_silu, x_i8, w_i8, scale_x, scale_w)
    print(f"Int8 GEMM + SiLU time: {int8_time:.6f} ms")
    measure_power(int8_gemm_silu, x_i8, w_i8, scale_x, scale_w, n_iterations=10_000)
    
    # 3. Observer i8 gemm and silu separately
    i8_gemm_time = measure_time(custom_ops.w8a8_matmul, x_i8, w_i8, scale_x, scale_w)
    print(f"Int8 GEMM time: {i8_gemm_time:.6f} ms")
    measure_power(custom_ops.w8a8_matmul, x_i8, w_i8, scale_x, scale_w, n_iterations=10_000)
    
    y = torch.matmul(X, W.t())
    silu_time = measure_time(torch.nn.functional.silu, y)
    print(f"SiLU time: {silu_time:.6f} ms")
    measure_power(torch.nn.functional.silu, y)
    