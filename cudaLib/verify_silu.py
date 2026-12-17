import os 
import torch
from torch import nn

import gemm_cutlass

from utils_quant import *
from utils_power import measure_power

class SiLU(nn.Module):
    def forward(self, x):
        return torch.nn.functional.silu(x)
    
if __name__ == "__main__":
    
    d_type = torch.bfloat16
    device = "cuda"
    L = 2048
    d = 4096 * 3
    
    X = torch.randn(L, d, device=device, dtype=d_type)
    
    # 1. bf16 torch silu
    silu_layer = SiLU().to(device=device, dtype=d_type)
    silu_layer = torch.compile(silu_layer)
    
    torch_time = measure_time(silu_layer, X)
    print(f"torch silu time: {torch_time:.6f} ms")
    measure_power(silu_layer, X)
    
    # 2. Out int8 silu
    x_i8, scale_x = quantize_row_int8_symmetric_nd(X)
    
    our_time = measure_time(gemm_cutlass.func_silu_int8, x_i8, scale_x)
    print(f"our int8 silu time: {our_time:.6f} ms")
    measure_power(gemm_cutlass.func_silu_int8, x_i8, scale_x)
    
    # Check correctness
    y_torch = silu_layer(X)
    y_i8, scale_y = gemm_cutlass.func_silu_int8(x_i8, scale_x)
    y_deq = y_i8.to(torch.float32) * scale_y.unsqueeze(-1)
    
    max_diff = torch.max(torch.abs(y_torch - y_deq)).item()
    print(f"Max difference: {max_diff:.6f}")
    mse = torch.mean((y_torch - y_deq) ** 2).item()
    print(f"MSE: {mse:.6f}")
    