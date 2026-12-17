"""Standalone dense Ideogram DiT backbone (no Hugging Face dependencies)."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from operators import RMSNorm, FeedForward, compute_rope_params, Attention


class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d, eps = cfg['emb_dim'], cfg['norm_eps']
        self.attention = Attention(cfg)
        self.feed_forward = FeedForward(cfg)
        self.attention_norm1 = RMSNorm(d, eps)
        self.attention_norm2 = RMSNorm(d, eps)
        self.ffn_norm1 = RMSNorm(d, eps)
        self.ffn_norm2 = RMSNorm(d, eps)
        self.adaln_modulation = nn.Linear(cfg['adaln_dim'], 4*d)

    def forward(self, x, mask, cos, sin, cond, use_sdpa=False):
        sa, ga, sf, gf = self.adaln_modulation(cond).chunk(4, dim=-1)
        a = self.attention(self.attention_norm1(x) * (1 + sa),
                           mask, cos, sin, use_sdpa)
        x = x + ga.tanh() * self.attention_norm2(a)
        f = self.feed_forward(self.ffn_norm1(x) * (1 + sf))
        return x + gf.tanh() * self.ffn_norm2(f)


class TimestepEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.mlp_in = nn.Linear(dim, dim)
        self.mlp_out = nn.Linear(dim, dim)

    def forward(self, t):
        half = self.dim // 2
        f = torch.exp(torch.arange(half, device=t.device, dtype=torch.float32)
                      * (-math.log(1e4) / (half - 1)))
        phase = t.float().unsqueeze(-1) * 1e4 * f
        emb = torch.cat((phase.sin(), phase.cos()), dim=-1)
        if self.dim % 2:
            emb = F.pad(emb, (0, 1))
        return self.mlp_out(F.silu(self.mlp_in(emb.to(self.mlp_in.weight.dtype))))


class FinalLayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg['emb_dim']
        self.norm_final = nn.LayerNorm(d, eps=1e-6, elementwise_affine=False)
        self.linear = nn.Linear(d, cfg['in_channels'])
        self.adaln_modulation = nn.Linear(cfg['adaln_dim'], d)

    def forward(self, x, cond):
        return self.linear(self.norm_final(x) * (1 + self.adaln_modulation(F.silu(cond))))


class DiTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg.copy()
        d = cfg['emb_dim']
        self.input_proj = nn.Linear(cfg['in_channels'], d)
        self.llm_cond_norm = RMSNorm(cfg['llm_features_dim'], eps=1e-6)
        self.llm_cond_proj = nn.Linear(cfg['llm_features_dim'], d)
        self.t_embedding = TimestepEmbedding(d)
        self.adaln_proj = nn.Linear(d, cfg['adaln_dim'])
        self.embed_image_indicator = nn.Embedding(2, d)
        self.layers = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg['n_layers'])])
        self.final_layer = FinalLayer(cfg)

    def forward(self, hidden_states, timestep, encoder_hidden_states,
                position_ids, segment_ids, indicator, use_sdpa=False):
        dtype = self.input_proj.weight.dtype
        x = hidden_states.to(dtype)
        txt = encoder_hidden_states.to(dtype)
        image = (indicator == 2).unsqueeze(-1)
        text = (indicator == 3).unsqueeze(-1)
        x = self.input_proj(x * image) * image
        txt = self.llm_cond_proj(self.llm_cond_norm(txt * text)) * text
        x = x + txt + self.embed_image_indicator(image.squeeze(-1).long())
        cond = self.t_embedding(timestep)
        if timestep.ndim == 1:
            cond = cond.unsqueeze(1)
        cond = F.silu(self.adaln_proj(cond))
        cos, sin = compute_rope_params(position_ids, self.cfg['head_dim'],
                                      self.cfg['rope_theta'], self.cfg['mrope_section'])
        cos, sin = cos.to(dtype), sin.to(dtype)
        # True means attend. None means one unpadded sequence per batch item.
        mask = None if segment_ids is None else (
            segment_ids[:, None, :, None] == segment_ids[:, None, None, :])
        for block in self.layers:
            x = block(x, mask, cos, sin, cond, use_sdpa)
        return self.final_layer(x, cond)
