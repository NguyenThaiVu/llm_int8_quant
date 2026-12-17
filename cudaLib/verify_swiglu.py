"""
This script verify the correctness of SwiGLU (Swish-Gated Linear Unit): silu(x1) * x2.
"""
import os 
import torch 
from torch import nn
from utils_quant import *
from utils_power import measure_power

import gemm_cutlass
import custom_ops

class SWiGLU(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2, smooth_scale=None):
        y = torch.nn.functional.silu(x1) * x2
        if smooth_scale is not None:
            y = y / smooth_scale
        return y
    

if __name__ == "__main__":
    
    d_type = torch.bfloat16
    L = 2048
    d = 12288 # 9728, 12288, 17408
    
    X1 = torch.randn((L, d), dtype=d_type, device="cuda")
    X2 = torch.randn((L, d), dtype=d_type, device="cuda")
    smooth_scale = torch.ones((d), dtype=torch.float32, device="cuda")
    
    # 1. Torch SWiGLU
    swiglu_func = SWiGLU().to(device="cuda", dtype=d_type)
    swiglu_func = torch.compile(swiglu_func)
    
    Y = swiglu_func(X1, X2, smooth_scale) 
    
    swiglu_time = measure_time(swiglu_func, X1, X2, smooth_scale)
    print(f"PyTorch SWiGLU time: {swiglu_time:.6f} ms")
    measure_power(swiglu_func, X1, X2, smooth_scale, n_iterations=10_000)
    
    # ==================================================================
    # 2. Our SWiGLU
    x1_i8, scale_x1 = quantize_row_int8_symmetric_nd(X1)
    x2_i8, scale_x2 = quantize_row_int8_symmetric_nd(X2)
    
    y_i8, scale_y = custom_ops.silu_mul_int8(x1_i8, scale_x1, x2_i8, scale_x2, smooth_scale, True)
        
    our_silu_time_compile = measure_time(custom_ops.silu_mul_int8, x1_i8, scale_x1,\
        x2_i8, scale_x2, smooth_scale, True)
    print(f"Our SWiGLU: {our_silu_time_compile:.6f} ms")
    
    measure_power(custom_ops.silu_mul_int8, x1_i8, scale_x1,\
                x2_i8, scale_x2, smooth_scale, True, n_iterations=10_000)
    
    # Compare results
    y_deq = y_i8.to(torch.float32) * scale_y.unsqueeze(-1)
    max_diff = torch.max(torch.abs(Y - y_deq))
    print(f"Max difference: {max_diff:.6f}")
    mse = torch.mean(torch.abs(Y - y_deq) / (torch.abs(Y) + 1e-6))
    print(f"Mean relative error: {mse:.6f}")
    
    # 3. Our improved SWiGLU 
    inv_smooth_scale = 1.0 / smooth_scale
    inv_smooth_scale = inv_smooth_scale.contiguous()
    
    print(f"[DEBUG] x1_i8 shape: {x1_i8.shape}, x2_i8 shape: {x2_i8.shape}")
    print(f"[DEBUG] inv_smooth_scale shape: {inv_smooth_scale.shape}")
    print(f"[DEBUG] scale_x1 shape: {scale_x1.shape}, scale_x2 shape: {scale_x2.shape}")
    
    our_swiglu_time = measure_time(custom_ops.swiglu_i8, x1_i8, scale_x1,\
        x2_i8, scale_x2, inv_smooth_scale)
    print(f"Our SWiGLU improved time: {our_swiglu_time:.6f} ms")
    measure_power(custom_ops.swiglu_i8, x1_i8, scale_x1,\
                x2_i8, scale_x2, inv_smooth_scale, n_iterations=10_000)
    
    speedup_torch = swiglu_time / our_swiglu_time
    print(f"Speedup over PyTorch SWiGLU: {speedup_torch:.2f}x")
    
    y_i8, scale_y = custom_ops.swiglu_i8(x1_i8, scale_x1,\
                                x2_i8, scale_x2, inv_smooth_scale)
    Y_deq = y_i8.to(torch.float32) * scale_y.unsqueeze(-1)
    
    max_diff = torch.max(torch.abs(Y - y_deq))
    print(f"Max difference: {max_diff:.6f}")
    mse = torch.mean(torch.abs(Y - y_deq) / (torch.abs(Y) + 1e-6))
    print(f"Mean relative error: {mse:.6f}")
    print(f"Y value: {Y[:5, :5]}")
    print(f"Y_deq value: {Y_deq[:5, :5]}")
    
    
    

    