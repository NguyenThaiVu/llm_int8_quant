"""Primitive transformer operators: the main entry point for custom CUDA kernels."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        # Explicit FP32 reduction; cast back to activation dtype.
        xf = x.float()
        return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.eps)
                * self.weight.float()).to(x.dtype)


class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d, h = cfg['emb_dim'], cfg['hidden_dim']
        self.w1 = nn.Linear(d, h, bias=False)
        self.w2 = nn.Linear(h, d, bias=False)
        self.w3 = nn.Linear(d, h, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


def compute_rope_params(position_ids, head_dim, theta, sections):
    # Positions are (B, L, 3); keep positions/frequencies in FP32.
    with torch.autocast(device_type=position_ids.device.type, enabled=False):
        inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2,
                                      device=position_ids.device, dtype=torch.float32) / head_dim))
        phases = position_ids.float().unsqueeze(-1) * inv  # B,L,3,D/2
        freq = phases[:, :, 0, :].clone()
        for axis in (1, 2):
            idx = torch.arange(axis, sections[axis]*3, 3, device=freq.device)
            freq[..., idx] = phases[:, :, axis, idx]
        freq = torch.cat((freq, freq), dim=-1)
        return freq.cos(), freq.sin()


def apply_rope(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return x * cos[:, None] + torch.cat((-b, a), dim=-1) * sin[:, None]


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg['emb_dim']
        self.n_heads, self.head_dim = cfg['n_heads'], cfg['head_dim']
        assert d == self.n_heads * self.head_dim
        self.to_q = nn.Linear(d, d, bias=False)
        self.to_k = nn.Linear(d, d, bias=False)
        self.to_v = nn.Linear(d, d, bias=False)
        self.norm_q = RMSNorm(self.head_dim, eps=1e-5)
        self.norm_k = RMSNorm(self.head_dim, eps=1e-5)
        # Match the pretrained Diffusers state_dict names.
        self.to_out = nn.ModuleList([nn.Linear(d, d, bias=False), nn.Dropout(0)])

    def forward(self, x, mask, cos, sin, use_sdpa=False):
        b, l, d = x.shape
        def heads(t):
            return t.reshape(b, l, self.n_heads, self.head_dim).transpose(1, 2)
        q = apply_rope(self.norm_q(heads(self.to_q(x))), cos, sin)
        k = apply_rope(self.norm_k(heads(self.to_k(x))), cos, sin)
        v = heads(self.to_v(x))
        if use_sdpa:
            context = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                                     dropout_p=0., is_causal=False)
        else:
            scores = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
            if mask is not None:
                scores = scores.masked_fill(~mask, float('-inf'))
            probs = torch.softmax(scores, dim=-1, dtype=torch.float32).to(v.dtype)
            context = probs @ v
        return self.to_out[0](context.transpose(1, 2).reshape(b, l, d))
