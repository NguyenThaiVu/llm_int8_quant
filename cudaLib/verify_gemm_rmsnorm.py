import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import torch 
from torch import nn

from utils_quant import quantize_row_int8_symmetric_nd, measure_time
from utils_power import measure_power

import custom_ops
import gemm_cutlass


class GEMM_RMSNorm(nn.Module):
    def __init__(self, d, head_dim=128):
        super().__init__()
        self.head_dim = head_dim
        self.linear = nn.Linear(d, d, bias=False)
        self.rmsnorm = nn.RMSNorm(head_dim, eps=1e-6)

    def forward(self, x):
        x = self.linear(x)

        M, N = x.shape
        x = x.reshape(M, N // self.head_dim, self.head_dim)
        x = self.rmsnorm(x)

        return x.reshape(M, N)
    

class GEMM_i8_RMSNorm(nn.Module):
    def __init__(self, d, head_dim=128):
        super().__init__()
        self.head_dim = head_dim
        self.rmsnorm = nn.RMSNorm(head_dim, eps=1e-6)

    def forward(self, x_i8, scale_x, w_i8, scale_w):
        y = custom_ops.w8a8_matmul(
            x_i8, w_i8, scale_x, scale_w
        )

        M, N = y.shape
        y = y.reshape(M, N // self.head_dim, self.head_dim)
        y = self.rmsnorm(y)

        return y.reshape(M, N)
    
                
if __name__ == "__main__":
    
    device = "cuda"
    dtype = torch.bfloat16
    L = 2048
    d = 1024 * 4
    head_dim = 128
    n_head = d // head_dim
    
    X = torch.randn((L, d), device=device, dtype=dtype)
    
    # 1. Torch GEMM + RMSNorm
    gemm_rmsnorm = GEMM_RMSNorm(d).to(device=device, dtype=dtype)
    gemm_rmsnorm.eval()
    gemm_rmsnorm = torch.compile(gemm_rmsnorm)
    
    Y_torch = gemm_rmsnorm(X)
    time_torch = measure_time(gemm_rmsnorm, X)
    print(f"PyTorch GEMM + RMSNorm time: {time_torch:.6f} ms")
    power_torch = measure_power(gemm_rmsnorm, X, n_warmup=1_000, n_iterations=10_000)
    
    # 2. Int8 GEMM + RMSNorm
    X_i8, scale_X = quantize_row_int8_symmetric_nd(X)
    W_i8, scale_W = quantize_row_int8_symmetric_nd(gemm_rmsnorm.linear.weight)
    
    int8_gemm_rmsnorm = GEMM_i8_RMSNorm(d).to(device=device, dtype=dtype)
    int8_gemm_rmsnorm = torch.compile(int8_gemm_rmsnorm)
    
    int8_time = measure_time(int8_gemm_rmsnorm, X_i8, scale_X, W_i8, scale_W)
    print(f"Int8 GEMM + RMSNorm time: {int8_time:.6f} ms")
    measure_power(int8_gemm_rmsnorm, X_i8, scale_X, W_i8, scale_W, n_iterations=10_000)
    
    # # 2.1. Int8 GEMM
    # print("\n[INFO] Profile Int8 GEMM only...")
    # measure_power(custom_ops.w8a8_matmul, X_i8, W_i8, scale_X, scale_W, n_iterations=10_000)
    
    # # 2.2. BF16 RMSNorm
    # print("\n[INFO] Profile BF16 RMSNorm only...")
    # Y_deq = custom_ops.w8a8_matmul(X_i8, W_i8, scale_X, scale_W)
    # torch_rmsnorm = nn.RMSNorm(d, eps=1e-6).to(device=device, dtype=dtype)
    # torch_rmsnorm = torch.compile(torch_rmsnorm)
    # measure_power(torch_rmsnorm, Y_deq, n_iterations=10_000)

    # 3. Our Fused GEMM + RMSNorm
    gamma = gemm_rmsnorm.rmsnorm.weight.float().contiguous()
    fused_time = measure_time(gemm_cutlass.func_fuse_gemm_rmsnorm, X_i8, W_i8, scale_X, scale_W, gamma, 1e-6, 2)
    print(f"Fused GEMM + RMSNorm time: {fused_time:.6f} ms")
    measure_power(gemm_cutlass.func_fuse_gemm_rmsnorm, X_i8, W_i8, scale_X, scale_W, gamma, 1e-6, 2, n_iterations=1_000)
    
    # 4. Compare results
    Y_i8, scale_Y = gemm_cutlass.func_fuse_gemm_rmsnorm(X_i8, W_i8, scale_X, scale_W, gamma, 1e-6, 2)
    Y_deq = (
        Y_i8.reshape(L, n_head, head_dim).float()
        * scale_Y.reshape(L, n_head, 1)
    ).reshape(L, d)
    
    print(f"[DEBUG] Shape of Y_i8: {Y_i8.shape}")
    print(f"[DEBUG] Shape of scale_Y: {scale_Y.shape}")
    
    max_diff = (Y_torch - Y_deq).abs().max()
    print(f"Max difference between Torch and fused GEMM + RMSNorm: {max_diff:.6f}")
    mse = (Y_torch - Y_deq).abs().mean()
    print(f"MSE between Torch and fused GEMM + RMSNorm: {mse:.6f}")
    