"""Load BF16 checkpoint shards directly into the custom DiT."""
import json
from pathlib import Path
import torch

from model import DiTModel


def load_pretrained(cfg, repo_id, device, dtype, cache_dir=None):
    from huggingface_hub import snapshot_download
    from safetensors import safe_open

    root = Path(snapshot_download(repo_id, cache_dir=cache_dir,
                                  allow_patterns=['transformer/*'])) / 'transformer'
    checkpoint_cfg = json.loads((root / 'config.json').read_text())
    mapping = {'num_layers': 'n_layers', 'num_attention_heads': 'n_heads',
               'attention_head_dim': 'head_dim', 'intermediate_size': 'hidden_dim',
               'in_channels': 'in_channels', 'llm_features_dim': 'llm_features_dim',
               'adaln_dim': 'adaln_dim', 'rope_theta': 'rope_theta',
               'mrope_section': 'mrope_section', 'norm_eps': 'norm_eps'}
    for k, v in mapping.items():
        if k in checkpoint_cfg:
            expected = cfg[v]
            actual = checkpoint_cfg[k]
            if isinstance(expected, tuple):
                actual = tuple(actual)
            if actual != expected:
                raise ValueError(f'Config mismatch: {k}: {actual} != {expected}')

    with torch.device('meta'):
        model = DiTModel(cfg)
    expected = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    index = json.loads((root / 'diffusion_pytorch_model.safetensors.index.json').read_text())
    weight_map = index['weight_map']
    if set(weight_map) != set(expected):
        raise ValueError(f'Missing: {set(expected)-set(weight_map)}; extra: {set(weight_map)-set(expected)}')
    loaded = set()
    for shard in sorted(set(weight_map.values())):
        tensors = {}
        with safe_open(root / shard, framework='pt', device='cpu') as f:
            for key in f.keys():
                tensor = f.get_tensor(key)
                if key not in expected or tuple(tensor.shape) != expected[key]:
                    raise ValueError(f'Unexpected key or shape: {key}: {tensor.shape}')
                if tensor.dtype != torch.bfloat16:
                    raise ValueError(f'Expected BF16 checkpoint, got {tensor.dtype}: {key}')
                tensors[key] = tensor.to(device=device, dtype=dtype)
        model.load_state_dict(tensors, strict=False, assign=True)
        loaded.update(tensors)
        del tensors
    assert loaded == set(expected)
    assert all(not p.is_meta for p in model.parameters())
    return model.eval().requires_grad_(False)
