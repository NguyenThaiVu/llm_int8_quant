"""Qwen3.5-9B from scratch: text-only, inference, plain PyTorch.
Architecture and checkpoint conventions checked against Qwen's public config
and Hugging Face Transformers' Qwen3.5 implementation (Apache-2.0).
https://huggingface.co/Qwen/Qwen3.5-9B-Base
https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py
"""

# %% 0. Imports and configuration
import argparse
import json
import os
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F

QWEN35_CONFIG = dict(
    vocab_size=248320, emb_dim=4096, hidden_dim=12288, n_layers=32,
    n_heads=16, n_kv_groups=4, head_dim=256,
    linear_key_heads=16, linear_value_heads=32,
    linear_key_dim=128, linear_value_dim=128, conv_kernel=4,
    layer_types=['linear_attention'] * 3 + ['full_attention'],
    rope_base=10_000_000, partial_rotary_factor=0.25,
    context_length=262144, rms_eps=1e-6, dtype=torch.bfloat16,
)
QWEN35_CONFIG['layer_types'] *= 8

# 1. Architecture: feed-forward and normalization
class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d, h = cfg['emb_dim'], cfg['hidden_dim']
        kw = dict(bias=False, dtype=cfg['dtype'])
        self.gate_proj = nn.Linear(d, h, **kw)
        self.up_proj = nn.Linear(d, h, **kw)
        self.down_proj = nn.Linear(h, d, **kw)

    def forward(self, x):
        x1 = self.gate_proj(x)
        x1 = F.silu(x1)
        x2 = self.up_proj(x)
        y = x1 * x2
        y = self.down_proj(y)
        return y

class RMSNorm(nn.Module):
    """Qwen3.5 uses a zero-centered weight: multiply by (1 + weight)."""
    def __init__(self, dim, eps=1e-6, dtype=torch.bfloat16):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim, dtype=dtype))

    def forward(self, x):
        y = x.float()
        y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + self.eps)
        return (y * (1.0 + self.weight.float())).to(x.dtype)


class RMSNormGated(nn.Module):
    """DeltaNet output norm: ordinary RMSNorm followed by a SiLU gate."""
    def __init__(self, dim, eps=1e-6, dtype=torch.bfloat16):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=dtype))

    def forward(self, x, z):
        y = x.float()
        y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + self.eps)
        y = y.to(x.dtype) * self.weight
        return (y * F.silu(z.float())).to(x.dtype)


# 2. Partial rotary position embedding (text only)
def compute_rope_params(cfg, positions, dtype):
    dim = int(cfg['head_dim'] * cfg['partial_rotary_factor'])
    freq = cfg['rope_base'] ** (-torch.arange(0, dim, 2,
               device=positions.device, dtype=torch.float32) / dim)
    angles = positions.float()[:, None] * freq[None, :]
    angles = torch.cat((angles, angles), dim=-1)
    return angles.cos().to(dtype), angles.sin().to(dtype)


def apply_rope(x, cos, sin):
    # x: [batch, heads, sequence, head_dim]; rotate only the first 25%.
    d = cos.shape[-1]
    rot, rest = x[..., :d], x[..., d:]
    a, b = rot.chunk(2, dim=-1)
    rotated = rot * cos + torch.cat((-b, a), dim=-1) * sin
    return torch.cat((rotated, rest), dim=-1)


# 3. Full attention (GQA with sigmoid output gate)
class GroupedQueryAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.h, self.kv, self.d = cfg['n_heads'], cfg['n_kv_groups'], cfg['head_dim']
        self.groups = self.h // self.kv
        kw = dict(bias=False, dtype=cfg['dtype'])
        e = cfg['emb_dim']
        self.q_proj = nn.Linear(e, 2 * self.h * self.d, **kw)
        self.k_proj = nn.Linear(e, self.kv * self.d, **kw)
        self.v_proj = nn.Linear(e, self.kv * self.d, **kw)
        self.o_proj = nn.Linear(self.h * self.d, e, **kw)
        self.q_norm = RMSNorm(self.d, cfg['rms_eps'], cfg['dtype'])
        self.k_norm = RMSNorm(self.d, cfg['rms_eps'], cfg['dtype'])

    def forward(self, x, mask, cos, sin, cache=None):
        B, T, _ = x.shape
        q, gate = self.q_proj(x).reshape(B, T, self.h, 2 * self.d).chunk(2, -1)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).reshape(B, T, self.kv, self.d)).transpose(1, 2)
        v = self.v_proj(x).reshape(B, T, self.kv, self.d).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if cache is not None:
            if 'k' in cache:
                k = torch.cat((cache['k'], k), dim=2)
                v = torch.cat((cache['v'], v), dim=2)
            cache.update(k=k, v=v)
        k = k.repeat_interleave(self.groups, dim=1)
        v = v.repeat_interleave(self.groups, dim=1)
        scores = (q @ k.transpose(-1, -2)) * self.d ** -0.5
        scores = scores.masked_fill(mask, float('-inf'))
        probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        y = (probs @ v).transpose(1, 2).reshape(B, T, -1)
        return self.o_proj(y * gate.reshape(B, T, -1).sigmoid())


# 4. Linear attention (Gated DeltaNet)
def gated_delta_rule(q, k, v, g, beta, state=None):
    """Reference recurrence; FP32 state, no fused kernels.
    q,k: [B,T,H,K]; v: [B,T,H,V]; g,beta: [B,T,H].
    """
    dtype = q.dtype
    q, k, v, g, beta = (a.float() for a in (q, k, v, g, beta))
    q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6)
    k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
    q = q * q.shape[-1] ** -0.5
    B, T, H, K = q.shape
    V = v.shape[-1]
    if state is None:
        state = torch.zeros(B, H, K, V, device=q.device, dtype=torch.float32)
    outputs = []
    for t in range(T):
        qt, kt, vt = q[:, t], k[:, t], v[:, t]
        state = state * g[:, t].exp()[..., None, None]
        predicted = (state * kt[..., None]).sum(dim=-2)
        delta = (vt - predicted) * beta[:, t, :, None]
        state = state + kt[..., None] * delta[..., None, :]
        outputs.append((state * qt[..., None]).sum(dim=-2))
    return torch.stack(outputs, dim=1).to(dtype), state


class GatedDeltaNet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.hk, self.hv = cfg['linear_key_heads'], cfg['linear_value_heads']
        self.dk, self.dv = cfg['linear_key_dim'], cfg['linear_value_dim']
        self.kdim, self.vdim = self.hk * self.dk, self.hv * self.dv
        self.conv_dim = 2 * self.kdim + self.vdim
        self.kernel = cfg['conv_kernel']
        e = cfg['emb_dim']
        kw = dict(bias=False, dtype=cfg['dtype'])
        self.in_proj_qkv = nn.Linear(e, self.conv_dim, **kw)
        self.in_proj_z = nn.Linear(e, self.vdim, **kw)
        self.in_proj_b = nn.Linear(e, self.hv, **kw)
        self.in_proj_a = nn.Linear(e, self.hv, **kw)
        self.conv1d = nn.Conv1d(self.conv_dim, self.conv_dim, self.kernel,
                                groups=self.conv_dim, padding=0, **kw)
        self.dt_bias = nn.Parameter(torch.ones(self.hv, dtype=torch.float32))
        self.A_log = nn.Parameter(torch.zeros(self.hv, dtype=torch.float32))
        self.norm = RMSNormGated(self.dv, cfg['rms_eps'], cfg['dtype'])
        self.out_proj = nn.Linear(self.vdim, e, **kw)

    def forward(self, x, cache=None):
        B, T, _ = x.shape
        qkv = self.in_proj_qkv(x).transpose(1, 2)
        z = self.in_proj_z(x).reshape(B, T, self.hv, self.dv)
        beta = self.in_proj_b(x).sigmoid()
        g = -self.A_log.float().exp() * F.softplus(self.in_proj_a(x).float() + self.dt_bias.float())

        # Causal depthwise convolution: preserve raw input history when caching.
        if cache is not None and 'conv' in cache:
            conv_input = torch.cat((cache['conv'], qkv), dim=-1)
        else:
            conv_input = F.pad(qkv, (self.kernel - 1, 0))
        if cache is not None:
            cache['conv'] = conv_input[..., -(self.kernel - 1):].clone()
        qkv = F.silu(self.conv1d(conv_input)).transpose(1, 2)
        q, k, v = qkv.split((self.kdim, self.kdim, self.vdim), dim=-1)
        q = q.reshape(B, T, self.hk, self.dk)
        k = k.reshape(B, T, self.hk, self.dk)
        v = v.reshape(B, T, self.hv, self.dv)
        q = q.repeat_interleave(self.hv // self.hk, dim=2)
        k = k.repeat_interleave(self.hv // self.hk, dim=2)
        y, state = gated_delta_rule(q, k, v, g, beta,
                                    None if cache is None else cache.get('state'))
        if cache is not None:
            cache['state'] = state
        return self.out_proj(self.norm(y, z).reshape(B, T, self.vdim))

# 5. Transformer block and model
class TransformerBlock(nn.Module):
    def __init__(self, cfg, layer_idx):
        super().__init__()
        self.layer_type = cfg['layer_types'][layer_idx]
        if self.layer_type == 'linear_attention':
            self.linear_attn = GatedDeltaNet(cfg)
        elif self.layer_type == 'full_attention':
            self.self_attn = GroupedQueryAttention(cfg)
        else:
            raise ValueError(self.layer_type)
        self.mlp = FeedForward(cfg)
        self.input_layernorm = RMSNorm(cfg['emb_dim'], cfg['rms_eps'], cfg['dtype'])
        self.post_attention_layernorm = RMSNorm(cfg['emb_dim'], cfg['rms_eps'], cfg['dtype'])

    def forward(self, x, mask, cos, sin, cache=None):
        residual = x
        x = self.input_layernorm(x)
        if self.layer_type == 'linear_attention':
            x = self.linear_attn(x, cache)
        else:
            x = self.self_attn(x, mask, cos, sin, cache)
        x = residual + x
        return x + self.mlp(self.post_attention_layernorm(x))


class Qwen35Model(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg['vocab_size'], cfg['emb_dim'], dtype=cfg['dtype'])
        self.trf_blocks = nn.ModuleList(TransformerBlock(cfg, i) for i in range(cfg['n_layers']))
        self.final_norm = RMSNorm(cfg['emb_dim'], cfg['rms_eps'], cfg['dtype'])
        self.out_head = nn.Linear(cfg['emb_dim'], cfg['vocab_size'], bias=False, dtype=cfg['dtype'])

    def new_cache(self):
        return {'length': 0, 'layers': [{} for _ in self.trf_blocks]}

    def forward(self, in_idx, cache=None, last_logits_only=False):
        """Default returns [B,T,vocab], exactly like the Qwen3 notebook.
        Optional cache: pass only NEW tokens on later calls.
        Assumes unpadded text sequences, with equal lengths within the batch.
        """
        x = self.tok_emb(in_idx)
        T = in_idx.shape[1]
        start = 0 if cache is None else cache['length']
        if T == 0 or start + T > self.cfg['context_length']:
            raise ValueError('Invalid sequence length')
        positions = torch.arange(start, start + T, device=x.device)
        cos, sin = compute_rope_params(self.cfg, positions, x.dtype)
        key_positions = torch.arange(start + T, device=x.device)
        mask = key_positions[None, :] > positions[:, None]
        for i, block in enumerate(self.trf_blocks):
            x = block(x, mask, cos, sin, None if cache is None else cache['layers'][i])
        if cache is not None:
            cache['length'] = start + T
        if last_logits_only:
            x = x[:, -1:]
        return self.out_head(self.final_norm(x))



def download_checkpoint(repo_id, model_folder):
    from huggingface_hub import hf_hub_download
    local_dir = Path(model_folder) / repo_id.split('/')[-1]
    local_dir.mkdir(parents=True, exist_ok=True)
    for filename in ('config.json', 'tokenizer.json', 'model.safetensors.index.json'):
        hf_hub_download(repo_id, filename, local_dir=local_dir)
    return local_dir


def get_model_config(local_dir, dtype=torch.bfloat16):
    with open(Path(local_dir) / 'config.json') as f:
        raw = json.load(f)['text_config']
    rope = raw['rope_parameters']
    cfg = dict(vocab_size=raw['vocab_size'], emb_dim=raw['hidden_size'],
        hidden_dim=raw['intermediate_size'], n_layers=raw['num_hidden_layers'],
        n_heads=raw['num_attention_heads'], n_kv_groups=raw['num_key_value_heads'],
        head_dim=raw['head_dim'], linear_key_heads=raw['linear_num_key_heads'],
        linear_value_heads=raw['linear_num_value_heads'], linear_key_dim=raw['linear_key_head_dim'],
        linear_value_dim=raw['linear_value_head_dim'], conv_kernel=raw['linear_conv_kernel_dim'],
        layer_types=raw['layer_types'], rope_base=rope['rope_theta'],
        partial_rotary_factor=rope['partial_rotary_factor'], context_length=raw['max_position_embeddings'],
        rms_eps=raw['rms_norm_eps'], dtype=dtype)
    return cfg


def checkpoint_key(name):
    prefix = 'model.language_model.'
    if name == 'tok_emb.weight':
        return prefix + 'embed_tokens.weight'
    if name == 'final_norm.weight':
        return prefix + 'norm.weight'
    if name == 'out_head.weight':
        return 'lm_head.weight'
    if name.startswith('trf_blocks.'):
        return prefix + 'layers.' + name[len('trf_blocks.'):]
    raise KeyError(name)


@torch.no_grad()
def load_weights_into_qwen(model, repo_id, local_dir):
    """Stream tensors from each shard. Skip vision and MTP weights entirely."""
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    with open(Path(local_dir) / 'model.safetensors.index.json') as f:
        weight_map = json.load(f)['weight_map']
    groups = {}
    for name, param in model.named_parameters():
        key = checkpoint_key(name)
        if key not in weight_map:
            raise KeyError(f'Missing checkpoint tensor: {key}')
        groups.setdefault(weight_map[key], []).append((name, key, param))
    for shard, entries in sorted(groups.items()):
        path = hf_hub_download(repo_id, shard, local_dir=local_dir)
        print(f'Loading {shard} ({len(entries)} text tensors)')
        with safe_open(path, framework='pt', device='cpu') as f:
            for name, key, param in entries:
                tensor = f.get_tensor(key)
                if tensor.shape != param.shape:
                    raise ValueError(f'{name}: {tensor.shape} != {param.shape}')
                param.copy_(tensor)
                del tensor
    return model


def initialize_model(repo_id, model_folder, device):
    local_dir = download_checkpoint(repo_id, model_folder)
    dtype = torch.bfloat16 if device.type == 'cuda' and torch.cuda.is_bf16_supported() else torch.float32
    cfg = get_model_config(local_dir, dtype)
    # Allocate directly on the target device, without random initialization or
    # an extra complete CPU/GPU model copy.
    with torch.device('meta'):
        model = Qwen35Model(cfg)
    model.to_empty(device=device)
    load_weights_into_qwen(model, repo_id, local_dir)
    model.eval()
    return model, cfg, local_dir


def load_tokenizer(local_dir):
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(Path(local_dir) / 'tokenizer.json'))


def generate_text_basic_stream(model, token_ids, max_new_tokens=64, eos_token_id=None, use_cache=True):
    """Greedy decoding for one prompt. Set use_cache=False for original behavior."""
    if token_ids.shape[0] != 1:
        raise ValueError('This generation helper expects one prompt')
    stop_ids = set() if eos_token_id is None else ({eos_token_id} if isinstance(eos_token_id, int) else set(eos_token_id))
    model.eval()
    with torch.no_grad():
        cache = model.new_cache() if use_cache else None
        for _ in range(max_new_tokens):
            logits = model(token_ids, cache=cache, last_logits_only=True)[:, -1]
            next_token = logits.argmax(dim=-1, keepdim=True)
            if next_token.item() in stop_ids:
                break
            yield next_token
            token_ids = next_token if use_cache else torch.cat((token_ids, next_token), dim=1)


def get_clean_generated_text(generated_text, tokenizer):
    # Decode together to preserve multi-token UTF-8 characters.
    ids = [token.item() for token in generated_text]
    return tokenizer.decode(ids, skip_special_tokens=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-folder', default=os.environ.get('MODEL_HUB_FOLDER', './models'))
    parser.add_argument('--repo-id', default='Qwen/Qwen3.5-9B-Base')
    parser.add_argument('--prompt', default='Describe the Vietnamese culture in detail.')
    parser.add_argument('--max-new-tokens', type=int, default=512)
    parser.add_argument('--no-cache', action='store_true')
    args = parser.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    model, cfg, local_dir = initialize_model(args.repo_id, args.model_folder, device)
    tokenizer = load_tokenizer(local_dir)
    token_ids = torch.tensor([tokenizer.encode(args.prompt, add_special_tokens=False).ids], device=device)
    stop_ids = [i for i in (tokenizer.token_to_id('<|endoftext|>'), tokenizer.token_to_id('<|im_end|>')) if i is not None]
    generated = generate_text_basic_stream(model, token_ids, args.max_new_tokens, stop_ids, not args.no_cache)
    print('Prompt:', args.prompt)
    print('Generated response:', get_clean_generated_text(generated, tokenizer))


if __name__ == '__main__':
    main()
