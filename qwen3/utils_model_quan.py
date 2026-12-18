from multiprocessing import context
import os 
import torch
import torch.nn as nn
import torch.nn.functional as F

import gemm_cutlass
from utils_quant import *
import custom_ops

MAX_SEQ_LEN = 2112 # 576 or 1040 or 2112 or 4224 or 8320
BATCH_SIZE = 1 # 1, 2, 16, 64, 128

class Custom_Softmax(nn.Module):
    def __init__(self, num_heads=1):
        super(Custom_Softmax, self).__init__()
        self.num_heads = num_heads
        
        self.is_quantized = False
        
    def forward(self, x, scale_x, mask):
        if self.is_quantized == False: 
            assert x.dtype == torch.float32 or \
                    x.dtype == torch.bfloat16 or \
                    x.dtype == torch.float16,\
                    "Expected floating point input in calibration mode"
            out = torch.softmax(x, dim=-1)
            return out, 1.0
        else:          
            assert x.dtype == torch.int8, "Expected int8 in quantization mode"
            assert scale_x.dtype == torch.float32, f"Expected float32 scale, got {scale_x.dtype}"
            # out_q, scale_out = gemm_cutlass.func_softmax_lastdim_int8_masking(
            #     x, scale_x, mask)
            out_q, scale_out = custom_ops.softmax_lastdim_int8_masking(x, scale_x, mask)
            return out_q, scale_out
    
    def finish_calibration(self):
        self.is_quantized = True  
        

class Custom_RMSNorm(torch.nn.Module):
    def __init__(self, d_model, eps=1e-6):
        super().__init__()
        self.d_model = d_model
        self.norm_shape = (d_model,)
        self.eps = eps
        self.weight = torch.nn.Parameter(torch.ones(d_model))
        self.is_quantized = False
    
    def forward(self, x, scale_x):
        if self.is_quantized == False:
            y = F.rms_norm(x, self.norm_shape, self.weight, eps=self.eps)
            return y
        else:
            assert x.dtype == torch.int8, "Expected int8 input in quantization mode"
            assert scale_x.dtype == torch.float32, f"Expected float32 scale, got {scale_x.dtype}"
            x_int8, scale_x = custom_ops.rmsnorm_int8(x, scale_x, self.weight, self.eps)
            return x_int8, scale_x
    
    def finish_calibration(self):
        self.is_quantized = True
        
        
class RMSNorm_Fuse_Quant(nn.Module):
    """
    This module fuse (1) RMSNorm and (2) quantization into single kernel
    This module has two execution modes:
    1. Calibration mode:
    - Input:
        x: (seq_len, emb_dim) in bf16
    - Output:
        y: (seq_len, emb_dim) in bf16
    
    2. Quantization mode:
    - Input: 
        x: (seq_len, emb_dim) in int8
    - Output:
        y: (seq_len, emb_dim) in int8
        scale_y: (seq_len,) in float32
        
    In the quantization mode, we fuse the RMSNorm and quantization into a single int8 kernel, 
    The quantization account for the outlier by using smooth_scale.
    """
    def __init__(self, emb_dim, eps=1e-6, dtype=torch.bfloat16):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(emb_dim, dtype=dtype))
        self.norm_shape = (emb_dim,)
        self.emb_dim = emb_dim
        
        self.is_quantized = False
        self.is_smooth_scale = False
        self.smooth_scale = nn.Parameter(torch.ones(emb_dim, dtype=torch.float32))

    def forward(self, x):
        if self.is_quantized == False:
            norm_x = F.rms_norm(x, normalized_shape=self.norm_shape,\
                                weight=self.weight, eps=self.eps)
            return norm_x
        else:
            if self.is_smooth_scale == False:
                fake_smooth_scale = torch.ones(self.emb_dim,\
                                    dtype=torch.float32, device=x.device)
                # Y_int8, scale_Y = gemm_cutlass.func_rmsnorm_quant(x, self.weight,\
                #                         fake_smooth_scale, self.eps)
                Y_int8, scale_Y = custom_ops.rmsnorm_quant(x, self.weight,\
                                        fake_smooth_scale, self.eps)
            else:
                # Y_int8, scale_Y = gemm_cutlass.func_rmsnorm_quant(x, self.weight,\
                #                         self.smooth_scale, self.eps)
                Y_int8, scale_Y = custom_ops.rmsnorm_quant(x, self.weight,\
                                        self.smooth_scale, self.eps)
            return Y_int8, scale_Y
    
    def finish_calibration(self):
        self.is_quantized = True
        
    def enable_smooth_scale(self, smooth_scale):
        """
        This function apply smooth scaling to quantization (for input activations) 
        Note:
        - Normal quantization: Y_int8 = Y / scale_Y
        - Smooth quantization: Y_int8 = (Y / smooth_scale) / scale_Y
        """
        self.is_smooth_scale = True
        self.smooth_scale.data.copy_(smooth_scale)
        
        
class Custom_RoPE(nn.Module):
    def __init__(self, num_heads, head_dim=None, return_bf16=False):
        super(Custom_RoPE, self).__init__()
        self.num_heads = num_heads
        # self.max_seq_len = max_seq_len
        self.head_dim = head_dim
        
        self.is_quantized = False
        self.return_bf16 = return_bf16
        
    def forward(self, x, scale_x, 
                    cos, scale_cos,
                    sin, scale_sin):
        origin_shape = x.shape
        origin_dtype = x.dtype
        
        if x.dim() == 2:
            seq_len, head_dim = x.shape
        elif x.dim() == 3:
            num_heads, seq_len, head_dim = x.shape
        elif x.dim() == 4:
            batch_size, num_heads, seq_len, head_dim = x.shape
        else:
            raise ValueError(f"Unsupported input dimensions: {x.dim()}")
        assert head_dim % 2 == 0, "Head dimension must be even"
        
        if self.is_quantized == False:
            # 1. Split x into first half and second half
            x1 = x[..., : head_dim // 2]  # First half
            x2 = x[..., head_dim // 2 :]  # Second half

            # 2. Adjust sin and cos shapes
            cos = cos[:seq_len, :].unsqueeze(0)  # Shape: (1, seq_len, head_dim)
            sin = sin[:seq_len, :].unsqueeze(0)

            # 3. Apply the rotary transformation
            rotated = torch.cat((-x2, x1), dim=-1)
            x_rotated = (x * cos) + (rotated * sin)
            
            # 4. Reshape back to original shape and dtype
            out = x_rotated.to(dtype=origin_dtype)
            out = out.view(origin_shape)  
            return out, 1.0
        else:
            assert x.dtype == torch.int8, "Expected int8 input in quantized mode"
            
            cos = cos[:seq_len, :]
            sin = sin[:seq_len, :]

            # Y_int8, scale_out = gemm_cutlass.func_apply_rope_int8(x, scale_x, \
            #                 cos, scale_cos,
            #                 sin, scale_sin)
            
            if self.return_bf16:
                Y_int8, scale_out = custom_ops.rope_int8(x, scale_x,
                                        cos, scale_cos, sin, scale_sin, return_bf16=True)
                Y_int8 = Y_int8.view(origin_shape)
            else:
                Y_int8, scale_out = custom_ops.rope_int8(x, scale_x, \
                                cos, scale_cos, sin, scale_sin)
                Y_int8 = Y_int8.view(origin_shape)
                scale_out = scale_out.view(origin_shape[:-1])
                
            return Y_int8, scale_out
    
    def finish_calibration(self):
        self.is_quantized = True
        

def compute_rope_params(head_dim, theta_base=10_000, context_length=4096, dtype=torch.float32):
    assert head_dim % 2 == 0, "Embedding dimension must be even"

    # Compute the inverse frequencies
    inv_freq = 1.0 / (theta_base ** (torch.arange(0, head_dim, 2, dtype=dtype)[: (head_dim // 2)].float() / head_dim))

    # Generate position indices
    positions = torch.arange(context_length, dtype=dtype)

    # Compute the angles
    angles = positions.unsqueeze(1) * inv_freq.unsqueeze(0)  # Shape: (context_length, head_dim // 2)

    # Expand angles to match the head_dim
    angles = torch.cat([angles, angles], dim=1)  # Shape: (context_length, head_dim)

    # Precompute sine and cosine
    cos = torch.cos(angles)
    sin = torch.sin(angles)

    return cos, sin
        


class Custom_Matmul(nn.Module):
    """
    C = A @ B^T
    This module perform matmul with two execution modes:
    1. Calibration mode:
    - Input:
        A: (M, K) - bf16
        B: (N, K) - bf16
    - Output:
        C: (M, N) - bf16
    
    2. Quantization mode:
    - Input:
        A: (M, K)  - int8
        B: (N, K) - int8
        scale_A: (M,) - float32
        scale_B: (N,) - float32
    - Output:
        C: (M, N) - int8
        scale_C: (M,) - float32
    """
    def __init__(self, num_heads=1, is_return_float=False):
        super().__init__()
        self.num_heads = num_heads
        self.is_return_float = is_return_float
        
        self.out_observer = MinMaxObserverPerLastDim(max_seq_len=MAX_SEQ_LEN)
        self.scale_out = None

        self.is_quantized = False
        
    def forward(self, A, scale_A, B, scale_B):
        if self.is_quantized == False:
            if A.dim() == 2:
                C = torch.matmul(A, B.T)
            elif (A.dim() == 3) or (A.dim() == 4):
                C = torch.matmul(A, B.transpose(-2, -1))
            else:
                raise ValueError(f"Unsupported input dimensions: {A.dim()}")
            self.out_observer(C)
            return C, 1.0
        else:
            if (A.dim() == 2) or (A.dim() == 3) or (A.dim() == 4):
                if self.is_return_float:
                    C = custom_ops.w8a8_matmul(A, B, scale_A, scale_B)
                    return C, 1.0
                else:
                    M = A.shape[-2]
                    if M > self.scale_out.shape[-1]:
                        raise ValueError("Output row position not calibrated")

                    scale_C = self.scale_out[:, :M]

                    if A.ndim < 4:
                        scale_C = scale_C[0]

                    # Expand to match row dimensions of A
                    scale_C = scale_C.expand(A.shape[:-1]).contiguous()
                    row_scale = scale_A / scale_C
                    col_scale = scale_B
                    
                    C_i8 = custom_ops.w8a8o8_matmul_fusion(A, B, row_scale, col_scale)
                    return C_i8, scale_C
            else:
                raise ValueError(f"Unsupported input dimensions: {A.dim()}")
        
    def finish_calibration(self):
        self.scale_out = self.out_observer.get_scale().clone().to('cuda')
        self.is_quantized = True
        


class MinMaxObserverPerLastDim(nn.Module):
    """Tracks min and max values per last dimension."""
    def __init__(self, max_batch=BATCH_SIZE, max_seq_len=MAX_SEQ_LEN, num_heads=1):
        super().__init__()

        self.max_batch = max_batch
        self.max_seq_len = max_seq_len
        self.num_heads = num_heads

        self.register_buffer("max_abs", torch.zeros(num_heads, max_seq_len, dtype=torch.float32))
        self.register_buffer("seen_T", torch.tensor(0, dtype=torch.int32))

    @torch.no_grad()
    def forward(self, x):
        x = x.detach().float()

        if x.ndim == 2:
            T, _ = x.shape
            B = 1
            cur = x.abs().amax(dim=-1).unsqueeze(0)

        elif x.ndim == 3:
            B, T, _ = x.shape
            cur = x.abs().amax(dim=-1).amax(dim=0).unsqueeze(0)

        elif x.ndim == 4:
            B, H, T, _ = x.shape
            cur = x.abs().amax(dim=-1).amax(dim=0)

        else:
            raise ValueError(f"Unsupported shape: {x.shape}")

        if T > self.max_seq_len:
            raise ValueError("Sequence exceeds configured limit")

        if cur.shape[0] != self.num_heads:
            raise ValueError("Head count mismatch")

        self.max_abs[:, :T] = torch.maximum(
            self.max_abs[:, :T], cur
        )

        # Same max update, without Tensor.item() / CPU-GPU synchronization.
        self.seen_T.clamp_(min=T)
        return x

    def get_scale(self):
        T = self.seen_T.item()

        if T == 0:
            raise RuntimeError("Observer has not been calibrated")

        scale = (self.max_abs[:, :T] / 127.0).clamp_min(1e-8)
        scale = scale.to(torch.float32)
        scale = scale.to('cuda')
        return scale
    

class PerChannelAbsMaxObserver(nn.Module):
    """Tracks max(abs(x)) per last dimension (channel)."""
    def __init__(self, num_channels: int):
        super().__init__()
        self.amax = torch.zeros(num_channels, device='cuda')

    @torch.no_grad()
    def forward(self, x: torch.Tensor):
        # x: [*, C] -> reduce over all dims except last
        c = x.shape[-1]
        assert c == self.amax.numel()
        
        x_abs = x.abs()
        dims = list(range(x_abs.dim() - 1))
        cur = x_abs.amax(dim=dims) # shape: (C,)
        self.amax = torch.maximum(self.amax, cur)

    def get_amax(self):
        return self.amax

def compute_smooth_alpha(input_observer, weight, lambd=0.5):
    """
    Compute SmoothQuant alpha in full FP32 precision.
    Output:
        alpha: torch.float32 tensor of shape (in_features,)
    """

    # Activation stats
    max_a = input_observer.get_amax().to(torch.float32)  
    max_a = torch.clamp(max_a, min=1e-6)

    # Weight stats
    max_w = weight.detach().abs().amax(dim=0).to(torch.float32)
    max_w = torch.clamp(max_w, min=1e-6)

    # Compute alpha
    alpha = torch.pow(max_a, lambd) / torch.pow(max_w, (1.0 - lambd))
    alpha = torch.clamp(alpha, min=0.01, max=100.0)
    return alpha


class Custom_Linear(nn.Module):
    def __init__(self, in_features, out_features, max_seq_len=MAX_SEQ_LEN, is_return_float=False):
        super().__init__()

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.in_features = in_features
        self.out_features = out_features

        # Weight quantization
        self.weight_q = torch.empty(out_features, in_features, dtype=torch.int8)
        self.scale_w = torch.ones(out_features, dtype=torch.float32, device='cuda')

        # SmoothQuant
        self.smooth_alpha = torch.ones(in_features, dtype=torch.float32)
        self.in_observer = PerChannelAbsMaxObserver(in_features)

        # Output scale calibration
        self.out_observer = MinMaxObserverPerLastDim(max_seq_len=max_seq_len)
        self.register_buffer("scale_y", None)

        self.is_quantized = False
        self.is_return_float = is_return_float
        self.collect_stats = True

    def forward(self, x, scale_x):
        if not self.is_quantized:
            if self.collect_stats:
                self.in_observer(x)

            out = torch.matmul(x, self.weight.t())

            if self.collect_stats:
                self.out_observer(out.reshape(-1, out.shape[-2], out.shape[-1]))

            return out, 1.0

        else:
            assert x.dtype == torch.int8, "Expect int8 input in quantization"

            # Flatten for CUTLASS
            original_shape = x.shape[:-1]
            x_2d = x.reshape(-1, self.in_features).contiguous()
            sx = scale_x.reshape(-1).contiguous()

            if self.is_return_float:
                out = custom_ops.w8a8_matmul(x_2d, self.weight_q, sx, self.scale_w)   
                return out.reshape(*original_shape, self.out_features), 1.0

            else:
                # Output scales: [1, T_calib] -> [T]
                T = x.shape[-2]

                if T > self.scale_y.shape[1]:
                    raise ValueError("Sequence length exceeds calibration")

                if T == 1:
                    # Decoding: position is unknown, use global calibrated scale
                    sy = self.scale_y.amax().expand(original_shape)
                else:
                    # Prefill: calibrated scale for each token position
                    sy = self.scale_y[0, :T].expand(original_shape)

                sy = sy.reshape(-1).contiguous()

                # Fused INT8 GEMM
                try:
                    row_scale = (sx / sy).contiguous()
                    col_scale = self.scale_w
                except Exception as e:
                    print(f"Error in computing row_scale and col_scale: {e}")
                    print(f"sx shape: {sx.shape}, sy shape: {sy.shape}, scale_w shape: {self.scale_w.shape}")
                    raise

                out_i8 = custom_ops.w8a8o8_matmul_fusion(x_2d, self.weight_q, row_scale, col_scale)

                out_i8 = out_i8.reshape(*original_shape, self.out_features)
                scale_out = sy.reshape(original_shape)

                return out_i8, scale_out

    @torch.no_grad()
    def finish_calibration(self, alpha=None):
        # SmoothQuant
        if alpha is None:
            alpha = compute_smooth_alpha(self.in_observer, self.weight)

        self.smooth_alpha = alpha

        # Quantize smoothed weights
        w_smooth = self.weight * alpha.unsqueeze(0)
        self.weight_q, self.scale_w = quantize_row_int8_symmetric_nd(w_smooth)

        # Preserve per-token calibrated output scales: [1, T]
        self.scale_y = self.out_observer.get_scale().to(self.scale_w.device)

        self.is_quantized = True

        # Release calibration memory
        self.weight = None
        self.in_observer = None
        self.out_observer = None



class Custom_Silu(nn.Module):
    def __init__(self, emb_dim, dtype=torch.bfloat16):
        super().__init__()
        self.emb_dim = emb_dim
        self.dtype = dtype

        self.is_quantized = False
        self.is_smooth_scale = False
        
        self.smooth_alpha = torch.ones(emb_dim, dtype=torch.float32)
        self.register_buffer("inv_smooth_scale", torch.ones(emb_dim, dtype=torch.float32))

    def forward(self, x1, scale_x1, x2, scale_x2):
        if not self.is_quantized:
            x_silu = torch.nn.functional.silu(x1)
            x = x_silu * x2
            return x
        else:
            assert x1.dtype == torch.int8 and x2.dtype == torch.int8,\
                "Expected int8 inputs in quantized mode"

            # x_int8, x_scale = custom_ops.silu_mul_int8(
            #     x1, scale_x1,
            #     x2, scale_x2,
            #     self.smooth_alpha, True
            # )
            x_i8, x_scale = custom_ops.swiglu_i8(x1, scale_x1,\
                                x2, scale_x2, self.inv_smooth_scale)
            
            return x_i8, x_scale

    def finish_calibration(self):
        self.is_quantized = True

    def enable_smooth_scale(self, smooth_alpha_value):
        """
        This function apply smooth scaling to quantization (for input activations) 
        Note:
        - Normal quantization: Y_int8 = Y / scale_Y
        - Smooth quantization: Y_int8 = (Y / smooth_scale) / scale_Y
        """
        assert smooth_alpha_value.shape == (self.emb_dim,)
        self.is_smooth_scale = True
        
        smooth_alpha_value = smooth_alpha_value.to(torch.float32)
        self.smooth_alpha = smooth_alpha_value
        self.inv_smooth_scale = 1.0 / smooth_alpha_value
        
class Custom_FeedForward(nn.Module):
    """
    In the FNN, we use SmoothQuant for all fc1, fc2, and fc3 layers to 
    minimize the quantization error due to activation outlier.
    
    We use the same smooth_alpha for both fc1 and fc2, 
    since they have the same input activation X.
    """
    def __init__(self, cfg):
        super().__init__()

        self.fc1 = Custom_Linear(cfg["emb_dim"], cfg["hidden_dim"], max_seq_len=MAX_SEQ_LEN)
        self.fc2 = Custom_Linear(cfg["emb_dim"], cfg["hidden_dim"], max_seq_len=MAX_SEQ_LEN)
        self.fc3 = Custom_Linear(cfg["hidden_dim"], cfg["emb_dim"], max_seq_len=MAX_SEQ_LEN)
        self.silu_layer = Custom_Silu(cfg["hidden_dim"])
        
        self.is_quantized = False

    def forward(self, x, scale_x):
        if not self.is_quantized:
            x_fc1, _ = self.fc1(x, 1.0)
            x_fc2, _ = self.fc2(x, 1.0)
            x = self.silu_layer(x_fc1, 1.0, x_fc2, 1.0)
            out, _ = self.fc3(x, 1.0)
            return out, 1.0
        else:  
            X_smooth_q = x
            scale_x_smooth = scale_x         
            
            x_fc1_int8, scale_fc1 = self.fc1(X_smooth_q, scale_x_smooth)
            
            x_fc2_int8, scale_fc2 = self.fc2(X_smooth_q, scale_x_smooth)
            
            X_smooth_q, scale_x_smooth = self.silu_layer(x_fc1_int8, scale_fc1, 
                                                         x_fc2_int8, scale_fc2)
            
            out = custom_ops.w8a8_matmul(X_smooth_q, self.fc3.weight_q,\
                            scale_x_smooth, self.fc3.scale_w)
            
            return out, 1.0
        
    def finish_calibration(self):
        self.fc1.finish_calibration()
        fc1_smooth_alpha = self.fc1.smooth_alpha

        # fc2 uses the same smooth_alpha as fc1 
        self.fc2.finish_calibration(alpha=fc1_smooth_alpha) 
        self.fc3.finish_calibration()
        
        # Assign fc3's smooth_alpha to silu_layer's 
        fc3_smooth_alpha = self.fc3.smooth_alpha
        self.silu_layer.enable_smooth_scale(fc3_smooth_alpha)
        self.silu_layer.finish_calibration()
        
        self.is_quantized = True
        
        
# class Custom_GroupedQueryAttention(nn.Module):
#     def __init__(
#         self, d_in, num_heads, num_kv_groups, head_dim=None, dtype=torch.bfloat16, use_flash_attention=False
#     ):
#         super().__init__()
#         assert num_heads % num_kv_groups == 0, "num_heads must be divisible by num_kv_groups"

#         self.num_heads = num_heads
#         self.num_kv_groups = num_kv_groups
#         self.group_size = num_heads // num_kv_groups
#         self.dtype = dtype
#         self.use_flash_attention = use_flash_attention

#         if head_dim is None:
#             assert d_in % num_heads == 0, "`d_in` must be divisible by `num_heads` if `head_dim` is not set"
#             head_dim = d_in // num_heads

#         self.head_dim = head_dim
#         self.d_out = num_heads * head_dim

#         self.W_query = Custom_Linear(d_in, self.d_out).to(dtype)
#         self.W_key = Custom_Linear(d_in, num_kv_groups * head_dim).to(dtype)
#         self.W_value = Custom_Linear(d_in, num_kv_groups * head_dim).to(dtype)
#         self.out_proj = Custom_Linear(self.d_out, d_in, is_return_float=True).to(dtype)

#         if self.use_flash_attention:
#             self.query_rope = Custom_RoPE(num_heads, head_dim=head_dim, return_bf16=True).to(dtype)
#             self.key_rope = Custom_RoPE(num_kv_groups, head_dim=head_dim, return_bf16=True).to(dtype)
#         else:
#             self.query_rope = Custom_RoPE(num_heads, head_dim=head_dim).to(dtype)
#             self.key_rope = Custom_RoPE(num_kv_groups, head_dim=head_dim).to(dtype)
        
#         self.softmax_layer = Custom_Softmax(num_heads=num_heads).to(dtype)    
#         self.qk_score_layer = Custom_Matmul(num_heads=num_heads).to(dtype)
#         self.context_layer = Custom_Matmul(num_heads=num_heads, is_return_float=True).to(dtype)
        
#         self.q_norm = Custom_RMSNorm(head_dim, eps=1e-6).to(dtype)
#         self.k_norm = Custom_RMSNorm(head_dim, eps=1e-6).to(dtype)
        
        
#         self.is_quantized = False

#     def forward(self, x, scale_x, mask, cos, scale_cos, sin, scale_sin):
#         num_tokens, _ = x.shape

#         if self.is_quantized == False:  
#             queries, _ = self.W_query(x, 1.0)
#             keys, _ = self.W_key(x, 1.0)
#             values, _ = self.W_value(x, 1.0)
            
#             # Reshape and transpose for multi-head attention
#             queries = queries.view(num_tokens, self.num_heads, self.head_dim).transpose(0, 1)
#             keys = keys.view(num_tokens, self.num_kv_groups, self.head_dim).transpose(0, 1)
#             values = values.view(num_tokens, self.num_kv_groups, self.head_dim).transpose(0, 1)
            
#             # Normalize Q and K
#             queries = self.q_norm(queries, 1.0)
#             keys = self.k_norm(keys, 1.0)
            
#             # Apply RoPE to Q and K
#             queries, _ = self.query_rope(queries, 1.0, cos, 1.0, sin, 1.0)
#             keys, _ = self.key_rope(keys, 1.0, cos, 1.0, sin, 1.0)
            
#             keys = keys.repeat_interleave(self.group_size, dim=0)
#             values = values.repeat_interleave(self.group_size, dim=0)
            
#             # Attention score 
#             attn_scores, _ = self.qk_score_layer(queries, 1.0, keys, 1.0) 
#             attn_scores = attn_scores.masked_fill(mask, -torch.inf)
#             attn_scores = attn_scores / (self.head_dim ** 0.5)
#             attn_weights, _ = self.softmax_layer(attn_scores, 1.0, 1.0)         
            
#             # Compute context
#             values = values.transpose(1, 2)  # Shape: (num_heads, head_dim, num_tokens)
#             context, _ = self.context_layer(attn_weights, 1.0, values, 1.0)
            
#             # Compute output
#             context = context.transpose(0, 1).reshape(num_tokens, self.d_out) 
#             out, _ = self.out_proj(context, 1.0)
#         else: 
#             # === Quantized computation ===
#             x_int8 = x
#             x_scale = scale_x
            
#             queries_int8, queries_scale = self.W_query(x_int8, x_scale)
#             keys_int8, keys_scale = self.W_key(x_int8, x_scale)
#             values_int8, values_scale = self.W_value(x_int8, x_scale)
            
#             # Reshape for multi-head 
#             queries_int8 = queries_int8.view(num_tokens, self.num_heads, self.head_dim).transpose(0, 1).contiguous()
#             queries_scale = queries_scale.unsqueeze(0).expand(self.num_heads, -1).contiguous()
            
#             keys_int8 = keys_int8.view(num_tokens, self.num_kv_groups, self.head_dim).transpose(0, 1).contiguous()
#             keys_scale = keys_scale.unsqueeze(0).expand(self.num_kv_groups, -1).contiguous()

#             values_int8 = values_int8.view(num_tokens, self.num_kv_groups, self.head_dim).transpose(0, 1).contiguous()
#             values_scale = values_scale.unsqueeze(0).expand(self.num_kv_groups, -1).contiguous()
            
#             # Normalize Q and K
#             queries_int8, queries_scale = self.q_norm(queries_int8, queries_scale)
#             keys_int8, keys_scale = self.k_norm(keys_int8, keys_scale)
            
#             if self.use_flash_attention:
#                 # INT8 RoPE input -> BF16 output
#                 queries, _ = self.query_rope(queries_int8, queries_scale,\
#                                 cos, scale_cos, sin, scale_sin)

#                 keys, _ = self.key_rope(keys_int8, keys_scale,\
#                                 cos, scale_cos, sin, scale_sin)

#                 values = (values_int8.float() * values_scale.unsqueeze(-1)).to(self.dtype)

#                 context = F.scaled_dot_product_attention(
#                     queries.unsqueeze(0),
#                     keys.unsqueeze(0),
#                     values.unsqueeze(0),
#                     dropout_p=0.0,
#                     is_causal=True,
#                     enable_gqa=True
#                 ).squeeze(0)

#             else:
#                 # Keep original INT8 RoPE for INT8 attention
#                 queries_int8, queries_scale = self.query_rope(queries_int8, queries_scale,\
#                                             cos, scale_cos, sin, scale_sin)
                
#                 keys_int8, keys_scale = self.key_rope(keys_int8, keys_scale,\
#                                             cos, scale_cos, sin, scale_sin)

#                 # Repeat K and V for grouped attention
#                 keys_int8 = keys_int8.repeat_interleave(self.group_size, dim=0)
#                 keys_scale = keys_scale.repeat_interleave(self.group_size, dim=0)
#                 values_int8 = values_int8.repeat_interleave(self.group_size, dim=0)
#                 values_scale = values_scale.repeat_interleave(self.group_size, dim=0)
                
#                 # Attention score 
#                 attn_scores_int8, attn_scores_scale = self.qk_score_layer(queries_int8,\
#                                                             queries_scale,\
#                                                             keys_int8,\
#                                                             keys_scale)
                
#                 attn_scores_scale = attn_scores_scale / (self.head_dim ** 0.5)
#                 attn_weights_int8, attn_weights_scale = self.softmax_layer(attn_scores_int8,\
#                                                         attn_scores_scale, mask)
                
#                 # Context 
#                 values_i8, values_scale = custom_ops.dequant_transpose_requant(values_int8, values_scale)
                
#                 context, _ = self.context_layer(attn_weights_int8,\
#                                                 attn_weights_scale,\
#                                                 values_i8,\
#                                                 values_scale)
                
#             # [Hq, S, D] -> [S, Hq * D]
#             context = context.transpose(0, 1).reshape(num_tokens, self.d_out).contiguous()
            
#             # Apply inverse SmoothQuant transformation
#             context_i8, context_scale = quantize_i8_compiled(context, self.out_proj.smooth_alpha)
#             out, _ = self.out_proj(context_i8, context_scale)
            
#         return out
    
#     def finish_calibration(self):
#         self.W_query.finish_calibration()
#         # Key and Value use the same smooth alpha as Query
#         smooth_query = self.W_query.smooth_alpha
#         self.W_key.finish_calibration(alpha=smooth_query) 
#         self.W_value.finish_calibration(alpha=smooth_query) 
        
#         self.q_norm.finish_calibration()
#         self.k_norm.finish_calibration()
#         self.query_rope.finish_calibration()
#         self.key_rope.finish_calibration()
#         self.softmax_layer.finish_calibration()
#         self.qk_score_layer.finish_calibration()
#         self.context_layer.finish_calibration()
#         self.out_proj.finish_calibration()
        
#         self.is_quantized = True


"""Replacement Custom_GroupedQueryAttention for the existing INT8 project.

Keep the project's Custom_Linear, Custom_RMSNorm, Custom_RoPE,
Custom_Softmax, Custom_Matmul and quantize_i8_compiled definitions/imports.
This file can replace the GQA class in the module where those names exist.
The CUTLASS extension is expected to expose func_fuse_gemm_rmsnorm.
"""
import torch
from torch import nn
from torch.nn import functional as F

import custom_ops
import gemm_cutlass


class Custom_GroupedQueryAttention(nn.Module):
    def __init__(
        self,
        d_in,
        num_heads,
        num_kv_groups,
        head_dim=None,
        dtype=torch.bfloat16,
        use_flash_attention=False,
        use_fused_qk=True,
        fused_config=2,
    ):
        super().__init__()
        assert num_heads % num_kv_groups == 0, (
            "num_heads must be divisible by num_kv_groups"
        )

        self.num_heads = num_heads
        self.num_kv_groups = num_kv_groups
        self.group_size = num_heads // num_kv_groups
        self.dtype = dtype
        self.use_flash_attention = use_flash_attention
        self.use_fused_qk = use_fused_qk
        self.fused_config = fused_config

        if head_dim is None:
            assert d_in % num_heads == 0, (
                "d_in must be divisible by num_heads"
            )
            head_dim = d_in // num_heads

        self.head_dim = head_dim
        self.d_out = num_heads * head_dim

        # Restrictions of the existing CUTLASS RMSNorm visitor.
        if self.use_fused_qk:
            if head_dim != 128:
                raise ValueError("Fused Q/K requires head_dim == 128")
            if d_in % 32 != 0:
                raise ValueError("Fused Q/K requires d_in divisible by 32")
            if fused_config not in (0, 1, 2):
                raise ValueError("fused_config must be 0, 1, or 2")

        self.W_query = Custom_Linear(d_in, self.d_out).to(dtype)
        self.W_key = Custom_Linear(
            d_in, num_kv_groups * head_dim
        ).to(dtype)
        self.W_value = Custom_Linear(
            d_in, num_kv_groups * head_dim
        ).to(dtype)
        self.out_proj = Custom_Linear(
            self.d_out, d_in, is_return_float=True
        ).to(dtype)

        if self.use_flash_attention:
            self.query_rope = Custom_RoPE(
                num_heads, head_dim=head_dim, return_bf16=True
            ).to(dtype)
            self.key_rope = Custom_RoPE(
                num_kv_groups, head_dim=head_dim, return_bf16=True
            ).to(dtype)
        else:
            self.query_rope = Custom_RoPE(
                num_heads, head_dim=head_dim
            ).to(dtype)
            self.key_rope = Custom_RoPE(
                num_kv_groups, head_dim=head_dim
            ).to(dtype)

        self.softmax_layer = Custom_Softmax(num_heads=num_heads).to(dtype)
        self.qk_score_layer = Custom_Matmul(num_heads=num_heads).to(dtype)
        self.context_layer = Custom_Matmul(
            num_heads=num_heads, is_return_float=True
        ).to(dtype)

        self.q_norm = Custom_RMSNorm(head_dim, eps=1e-6).to(dtype)
        self.k_norm = Custom_RMSNorm(head_dim, eps=1e-6).to(dtype)

        # Derived inference caches: prepare once, not in forward().
        self.register_buffer("gamma_q_fp32", None, persistent=False)
        self.register_buffer("gamma_k_fp32", None, persistent=False)

        self.is_quantized = False

    def _project_qk_int8(self, x, sx):
        """Return normalized Q/K with [heads, tokens, D] INT8 values
        and [heads, tokens] FP32 scales.
        x must already contain the inverse-SmoothQuant-transformed
        and quantized input used by the original projections.
        """
        num_tokens = x.shape[0]

        if self.use_fused_qk:
            # weight_q already includes the SmoothQuant weight transform.
            # Pass the true input scale sx, not sx / scale_y.
            q, sq = gemm_cutlass.func_fuse_gemm_rmsnorm(
                x,
                self.W_query.weight_q,
                sx,
                self.W_query.scale_w,
                self.gamma_q_fp32,
                self.q_norm.eps,
                self.fused_config,
            )
            k, sk = gemm_cutlass.func_fuse_gemm_rmsnorm(
                x,
                self.W_key.weight_q,
                sx,
                self.W_key.scale_w,
                self.gamma_k_fp32,
                self.k_norm.eps,
                self.fused_config,
            )

            # Fused output scales are already per-token, per-head:
            # [T, Hq] -> [Hq, T], [T, Hkv] -> [Hkv, T].
            q = q.view(
                num_tokens, self.num_heads, self.head_dim
            ).transpose(0, 1).contiguous()
            sq = sq.transpose(0, 1).contiguous()

            k = k.view(
                num_tokens, self.num_kv_groups, self.head_dim
            ).transpose(0, 1).contiguous()
            sk = sk.transpose(0, 1).contiguous()

            # RMSNorm has already been performed inside the epilogue.
            return q, sq, k, sk

        # Original quantized path for a controlled baseline comparison.
        q, sq = self.W_query(x, sx)
        k, sk = self.W_key(x, sx)

        q = q.view(
            num_tokens, self.num_heads, self.head_dim
        ).transpose(0, 1).contiguous()
        sq = sq.unsqueeze(0).expand(self.num_heads, -1).contiguous()

        k = k.view(
            num_tokens, self.num_kv_groups, self.head_dim
        ).transpose(0, 1).contiguous()
        sk = sk.unsqueeze(0).expand(self.num_kv_groups, -1).contiguous()

        q, sq = self.q_norm(q, sq)
        k, sk = self.k_norm(k, sk)
        return q, sq, k, sk

    def forward(self, x, scale_x, mask, cos, scale_cos, sin, scale_sin):
        num_tokens, _ = x.shape

        if not self.is_quantized:
            # Preserve the original BF16/calibration path.
            queries, _ = self.W_query(x, 1.0)
            keys, _ = self.W_key(x, 1.0)
            values, _ = self.W_value(x, 1.0)

            queries = queries.view(
                num_tokens, self.num_heads, self.head_dim
            ).transpose(0, 1)
            keys = keys.view(
                num_tokens, self.num_kv_groups, self.head_dim
            ).transpose(0, 1)
            values = values.view(
                num_tokens, self.num_kv_groups, self.head_dim
            ).transpose(0, 1)

            queries = self.q_norm(queries, 1.0)
            keys = self.k_norm(keys, 1.0)

            queries, _ = self.query_rope(
                queries, 1.0, cos, 1.0, sin, 1.0
            )
            keys, _ = self.key_rope(
                keys, 1.0, cos, 1.0, sin, 1.0
            )

            keys = keys.repeat_interleave(self.group_size, dim=0)
            values = values.repeat_interleave(self.group_size, dim=0)

            attn_scores, _ = self.qk_score_layer(
                queries, 1.0, keys, 1.0
            )
            attn_scores = attn_scores.masked_fill(mask, -torch.inf)
            attn_scores = attn_scores / (self.head_dim ** 0.5)
            attn_weights, _ = self.softmax_layer(attn_scores, 1.0, 1.0)

            values = values.transpose(1, 2)
            context, _ = self.context_layer(
                attn_weights, 1.0, values, 1.0
            )
            context = context.transpose(0, 1).reshape(
                num_tokens, self.d_out
            )
            out, _ = self.out_proj(context, 1.0)
            return out

        # Quantized input: use the existing SmoothQuant-adjusted X.
        x_int8 = x.contiguous()
        x_scale = scale_x.reshape(-1).contiguous()

        # Fused (or original) Q/K projections + RMSNorm.
        queries_int8, queries_scale, keys_int8, keys_scale = (
            self._project_qk_int8(x_int8, x_scale)
        )

        # V has no RMSNorm and retains its original calibrated row scales.
        values_int8, values_scale = self.W_value(x_int8, x_scale)
        values_int8 = values_int8.view(
            num_tokens, self.num_kv_groups, self.head_dim
        ).transpose(0, 1).contiguous()
        values_scale = values_scale.unsqueeze(0).expand(
            self.num_kv_groups, -1
        ).contiguous()

        if self.use_flash_attention:
            queries, _ = self.query_rope(
                queries_int8, queries_scale, cos, scale_cos, sin, scale_sin
            )
            keys, _ = self.key_rope(
                keys_int8, keys_scale, cos, scale_cos, sin, scale_sin
            )
            values = (
                values_int8.float() * values_scale.unsqueeze(-1)
            ).to(self.dtype)

            # Preserve existing causal SDPA behavior (no separate mask).
            context = F.scaled_dot_product_attention(
                queries.unsqueeze(0),
                keys.unsqueeze(0),
                values.unsqueeze(0),
                dropout_p=0.0,
                is_causal=True,
                enable_gqa=True,
            ).squeeze(0)
        else:
            queries_int8, queries_scale = self.query_rope(
                queries_int8, queries_scale, cos, scale_cos, sin, scale_sin
            )
            keys_int8, keys_scale = self.key_rope(
                keys_int8, keys_scale, cos, scale_cos, sin, scale_sin
            )

            keys_int8 = keys_int8.repeat_interleave(self.group_size, dim=0)
            keys_scale = keys_scale.repeat_interleave(self.group_size, dim=0)
            values_int8 = values_int8.repeat_interleave(self.group_size, dim=0)
            values_scale = values_scale.repeat_interleave(self.group_size, dim=0)

            attn_scores_int8, attn_scores_scale = self.qk_score_layer(
                queries_int8, queries_scale, keys_int8, keys_scale
            )
            attn_scores_scale = attn_scores_scale / (self.head_dim ** 0.5)
            attn_weights_int8, attn_weights_scale = self.softmax_layer(
                attn_scores_int8, attn_scores_scale, mask
            )

            values_i8, values_scale = custom_ops.dequant_transpose_requant(
                values_int8, values_scale
            )
            context, _ = self.context_layer(
                attn_weights_int8, attn_weights_scale,
                values_i8, values_scale
            )

        context = context.transpose(0, 1).reshape(
            num_tokens, self.d_out
        ).contiguous()

        context_i8, context_scale = quantize_i8_compiled(
            context, self.out_proj.smooth_alpha
        )
        out, _ = self.out_proj(context_i8, context_scale)
        return out

    @torch.no_grad()
    def finish_calibration(self):
        # Preserve shared SmoothQuant transformation across Q/K/V.
        self.W_query.finish_calibration()
        smooth_query = self.W_query.smooth_alpha
        self.W_key.finish_calibration(alpha=smooth_query)
        self.W_value.finish_calibration(alpha=smooth_query)

        self.q_norm.finish_calibration()
        self.k_norm.finish_calibration()

        # Prepare FP32 gamma caches for the fused path once. The original
        # RMSNorm weights remain unchanged for the unfused baseline.
        self.gamma_q_fp32 = self.q_norm.weight.detach().float().contiguous()
        self.gamma_k_fp32 = self.k_norm.weight.detach().float().contiguous()

        # Enforce the existing CUTLASS input layout/precision contract once.
        for projection in (self.W_query, self.W_key):
            projection.weight_q = projection.weight_q.contiguous()
            projection.scale_w = projection.scale_w.float().contiguous()

        self.query_rope.finish_calibration()
        self.key_rope.finish_calibration()
        self.softmax_layer.finish_calibration()
        self.qk_score_layer.finish_calibration()
        self.context_layer.finish_calibration()
        self.out_proj.finish_calibration()

        self.is_quantized = True

        



class TransformerBlock_Quant(nn.Module):
    def __init__(self, cfg, use_flash_attention=False):
        super().__init__()
        self.att = Custom_GroupedQueryAttention(
            d_in=cfg["emb_dim"],
            num_heads=cfg["n_heads"],
            head_dim=cfg["head_dim"],
            num_kv_groups=cfg["n_kv_groups"],
            dtype=cfg["dtype"],
            use_flash_attention=use_flash_attention)
        
        self.norm1 = RMSNorm_Fuse_Quant(cfg["emb_dim"], eps=1e-6, dtype=cfg["dtype"])
        
        self.norm2 = RMSNorm_Fuse_Quant(cfg["emb_dim"], eps=1e-6, dtype=cfg["dtype"])
        
        self.ff = Custom_FeedForward(cfg).to(cfg["dtype"])
        
        if cfg["head_dim"] is None:
            head_dim = cfg["emb_dim"] // cfg["n_heads"]
        else:
            head_dim = cfg["head_dim"]
        cos, sin = compute_rope_params(
            head_dim=head_dim,
            theta_base=cfg["rope_base"],
            # context_length=cfg["context_length"]
            context_length=MAX_SEQ_LEN
        )
        self.register_buffer("cos", cos.to(cfg["dtype"]))
        self.register_buffer("sin", sin.to(cfg["dtype"]))
        
        cos_int8, cos_scale = quantize_tensor(cos)
        sin_int8, sin_scale = quantize_tensor(sin)
        self.register_buffer("cos_int8", cos_int8)
        self.register_buffer("cos_scale", cos_scale)
        self.register_buffer("sin_int8", sin_int8)
        self.register_buffer("sin_scale", sin_scale)

        self.is_quantized = False

    def forward(self, x):
        # 1. Shortcut for attention block
        shortcut = x
        seq_len = x.shape[0]
        
        if self.is_quantized == False:
            x = self.norm1(x) 
            mask = torch.triu(torch.ones(seq_len, seq_len,\
                                device=x.device, dtype=torch.bool), diagonal=1)
            x = self.att(x, 1.0, mask, self.cos, 1.0, self.sin, 1.0)  
        else:
            x, x_scale = self.norm1(x)
            mask = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.uint8, device=x.device))
            x = self.att(
                x,
                x_scale,
                mask,
                self.cos_int8,
                self.cos_scale_host,
                self.sin_int8,
                self.sin_scale_host
            )
            
        x = x + shortcut  

        # Shortcut connection for feed-forward block
        shortcut = x
        if self.is_quantized == False:
            x = self.norm2(x)
            x, _ = self.ff(x, 1.0)
        else:
            x, scale_x = self.norm2(x)
            x, _ = self.ff(x, scale_x)
        x = x + shortcut  

        return x
    
    def finish_calibration(self):
        self.att.finish_calibration()
        self.norm1.finish_calibration()
        smooth_scale = self.att.W_query.smooth_alpha
        self.norm1.enable_smooth_scale(smooth_scale)
        
        self.ff.finish_calibration()
        self.norm2.finish_calibration()
        smooth_scale = self.ff.fc1.smooth_alpha
        self.norm2.enable_smooth_scale(smooth_scale)
        
        self.cos_scale_host = float(self.cos_scale.item())
        self.sin_scale_host = float(self.sin_scale.item())
        
        self.is_quantized = True