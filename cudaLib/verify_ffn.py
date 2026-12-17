import os 
import torch
from torch import nn
from utils_quant import *
from utils_power import measure_power

import custom_ops

class I8_FFN(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x_i8, scale_x,\
                    w1_i8, scale_w1,\
                    w2_i8, scale_w2,\
                    w3_i8, scale_w3):
        x1 = custom_ops.w8a8_matmul(x_i8, w1_i8, scale_x, scale_w1)
        x2 = custom_ops.w8a8_matmul(x_i8, w2_i8, scale_x, scale_w2)
        x = torch.nn.functional.silu(x1) * x2
        x_i8, scale_x = custom_ops.quantize_i8(x)
        y = custom_ops.w8a8_matmul(x_i8, w3_i8, scale_x, scale_w3)
        return y
    
class Our_FFN(nn.Module):
    def __init__(self, smooth_scale, L = 1024):
        super().__init__()
        self.register_buffer("inv_smooth_scale", smooth_scale.float().reciprocal())

        self.register_buffer("fake_scale",
            torch.ones(L, dtype=torch.float32, device=smooth_scale.device)
        )

    def forward(self, x_i8, scale_x,\
                    w1_i8, scale_w1,\
                    w2_i8, scale_w2,\
                    w3_i8, scale_w3):
        x1_i8 = custom_ops.w8a8o8_matmul_fusion(x_i8, w1_i8,\
                                    scale_x, scale_w1)
        x2_i8 = custom_ops.w8a8o8_matmul_fusion(x_i8, w2_i8,\
                                    scale_x, scale_w2)
        
        y_i8, scale_y = custom_ops.swiglu_i8(x1_i8, self.fake_scale,\
                                        x2_i8, self.fake_scale, self.inv_smooth_scale)
    
        y_i8 = custom_ops.w8a8o8_matmul_fusion(y_i8, w3_i8,\
                                    scale_y, scale_w3)
        return y_i8, self.fake_scale
    
    
if __name__ == "__main__":
    d_type = torch.bfloat16
    L = 4096

    # Qwen3 FFN configurations
    # d_model, d_ff = 2560, 9728    # Qwen3-4B
    d_model, d_ff = 4096, 12288     # Qwen3-8B
    # d_model, d_ff = 5120, 17408   # Qwen3-14B

    X = torch.randn((L, d_model), dtype=d_type, device="cuda")
    W1 = torch.randn((d_ff, d_model), dtype=d_type, device="cuda")
    W2 = torch.randn((d_ff, d_model), dtype=d_type, device="cuda")
    W3 = torch.randn((d_model, d_ff), dtype=d_type, device="cuda")

    # Quantize inputs and weights
    x_i8, scale_x = quantize_row_int8_symmetric_nd(X)
    w1_i8, scale_w1 = quantize_row_int8_symmetric_nd(W1)
    w2_i8, scale_w2 = quantize_row_int8_symmetric_nd(W2)
    w3_i8, scale_w3 = quantize_row_int8_symmetric_nd(W3)

    # Smooth scale operates on intermediate dimension
    smooth_scale = torch.ones(
        d_ff, dtype=torch.float32, device="cuda"
    )

    
    # ==================================================
    # 1. I8_FFN
    i8_ffn_func = I8_FFN().to(device="cuda", dtype=d_type)
    i8_ffn_func = torch.compile(i8_ffn_func)
    
    i8_ffn_time = measure_time(i8_ffn_func, x_i8, scale_x,\
                                w1_i8, scale_w1,\
                                w2_i8, scale_w2,\
                                w3_i8, scale_w3)
    print(f"I8_FFN time: {i8_ffn_time:.6f} ms")
    measure_power(i8_ffn_func, x_i8, scale_x,\
                                w1_i8, scale_w1,\
                                w2_i8, scale_w2,\
                                w3_i8, scale_w3, n_iterations=1_000)
    
    # ==================================================
    # 2. Our_FFN
    # ==================================================
    our_ffn_func = Our_FFN(smooth_scale, L=L).to(device="cuda")
    our_ffn_func = torch.compile(our_ffn_func)
    
    our_ffn_time = measure_time(our_ffn_func, x_i8, scale_x,\
                                w1_i8, scale_w1,\
                                w2_i8, scale_w2,\
                                w3_i8, scale_w3)
    
    print(f"Our_FFN time: {our_ffn_time:.6f} ms")
    measure_power(our_ffn_func, x_i8, scale_x,\
                                w1_i8, scale_w1,\
                                w2_i8, scale_w2,\
                                w3_i8, scale_w3, n_iterations=1_000)