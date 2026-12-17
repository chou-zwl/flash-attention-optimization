"""Qwen2 inference, Transformers 4.57.1, unpadded DynamicCache only."""
import math
import sys
from pathlib import Path
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
import torch
from transformers import AttentionInterface, AttentionMaskInterface
from transformers.masking_utils import sdpa_mask
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from dispatch import BACKENDS, expected_calls

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'FlashAttention_transformer' / 'Level2_tests'))
sys.path.insert(0, str(ROOT / 'DecodeFlash_extension'))
STATS = Counter()
SAFE = ContextVar('unpadded_dynamic_cache', default=False)

@contextmanager
def unpadded_dynamic_cache():
    # Caller guarantees no padding, custom mask, static cache or invalid KV slots.
    token = SAFE.set(True)
    try:
        yield
    finally:
        SAFE.reset(token)

def supported(module, q, k, v, mask, scaling, dropout, kwargs, decode):
    if not SAFE.get() or module.training or torch.is_grad_enabled() or dropout != 0 or mask is not None:
        return False
    if not getattr(module, 'is_causal', False) or kwargs.get('is_causal') is False:
        return False
    if kwargs.get('sliding_window') is not None or kwargs.get('output_attentions', False):
        return False
    if any(x.ndim != 4 or not x.is_cuda or x.dtype != torch.float16 for x in (q, k, v)):
        return False
    b, h, n, d = q.shape
    if not (b and h and n and k.shape == v.shape and k.shape[0] == b and k.shape[3] == d
            and k.shape[1] and k.shape[2] and h % k.shape[1] == 0 and q.device == k.device == v.device):
        return False
    if b > 65535 or h > 65535 or k.shape[2] > 2**31-129:
        return False
    if decode:
        if n != 1 or d not in (64, 128) or h // k.shape[1] > 8:
            return False
        if scaling is not None and not (math.isfinite(float(scaling)) and float(scaling) > 0):
            return False
    elif n <= 1 or k.shape[2] != n or d not in (32, 64, 128) or n*d > 2**31-1:
        return False
    elif scaling is not None and not math.isclose(float(scaling), d**-0.5, rel_tol=1e-6):
        return False
    for x, a in zip((q, k, v), (2 if decode else 8, 8, 8)):
        if x.stride(-1) != 1 or x.data_ptr() % (2*a):
            return False
        if any(s < 0 or (z > 1 and s % a) for z, s in zip(x.shape[:3], x.stride()[:3])):
            return False
    return True

def register_backends(prefill_warps=4, decode_warps=4, splits=8):
    if prefill_warps not in (2, 4) or decode_warps not in (1, 2, 4, 8) or not 1 <= splits <= 64:
        raise ValueError('Invalid launch configuration')
    from flash_attention import flash_attention
    from decode_attention import decode_attention
    def make_forward(mode):
        def forward(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
            args = (module, query, key, value, attention_mask, scaling, dropout, kwargs)
            if mode in ('prefill_only', 'full_custom') and supported(*args, decode=False):
                STATS['v32'] += 1
                return flash_attention(query, key, value, warps=prefill_warps, causal=True), None
            if mode in ('decode_only', 'full_custom') and supported(*args, decode=True):
                STATS['v11'] += 1
                return decode_attention(query, key, value, warps=decode_warps, splits=splits, scale=scaling), None
            STATS['sdpa'] += 1
            return sdpa_attention_forward(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kwargs)
        return forward
    for mode, backend in BACKENDS.items():
        AttentionInterface.register(backend, make_forward(mode))
        AttentionMaskInterface.register(backend, sdpa_mask)

def select_mode(model, mode):
    model.set_attn_implementation('sdpa' if mode == 'baseline' else BACKENDS[mode])
    STATS.clear()

def check_calls(mode, layers, steps):
    expected = expected_calls(mode, layers, steps) if mode != 'baseline' else dict(v32=0, v11=0, sdpa=0)
    actual = {k: STATS[k] for k in expected}
    if actual != expected:
        raise RuntimeError(f'{mode}: dispatch mismatch {actual} != {expected}')
