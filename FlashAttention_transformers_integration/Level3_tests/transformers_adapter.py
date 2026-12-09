"""Qwen2 inference backend for Transformers 4.57.1."""
import math
from collections import Counter
import torch
from transformers import AttentionInterface, AttentionMaskInterface
from transformers.masking_utils import sdpa_mask
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from flash_attention import flash_attention

BACKEND = 'v32_custom'
STATS = Counter()
WARPS = 4


def supported(module, q, k, v, mask, scaling, dropout, kwargs):
    # Conservative: only unmasked, equal-length causal prefill in inference.
    if module.training or torch.is_grad_enabled() or dropout != 0 or mask is not None:
        return False
    if not getattr(module, 'is_causal', False) or kwargs.get('is_causal') is False:
        return False
    if kwargs.get('sliding_window') is not None or kwargs.get('output_attentions', False):
        return False
    if any(x.ndim != 4 or not x.is_cuda or x.dtype != torch.float16 for x in (q,k,v)):
        return False
    b,h,n,d = q.shape
    if not (b and h and n > 1 and d in (32,64,128) and k.shape == v.shape
            and k.shape[0] == b and k.shape[2:] == (n,d) and k.shape[1]
            and h % k.shape[1] == 0 and q.device == k.device == v.device):
        return False
    if scaling is not None and not math.isclose(float(scaling), d**-0.5, rel_tol=1e-6):
        return False
    if n*d > 2**31-1 or b > 65535 or h > 65535:
        return False
    return all(x.stride(-1) == 1 and x.data_ptr()%16 == 0 and
               all(s >= 0 and (z == 1 or s%8 == 0) for z,s in zip(x.shape[:3],x.stride()[:3]))
               for x in (q,k,v))


def attention_forward(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    if supported(module, query, key, value, attention_mask, scaling, dropout, kwargs):
        STATS['v32'] += 1
        return flash_attention(query,key,value,warps=WARPS,causal=True), None
    # Preserve the original mask, scale and other SDPA arguments; never swallow kernel errors.
    STATS['sdpa'] += 1
    return sdpa_attention_forward(module,query,key,value,attention_mask,
                                  scaling=scaling,dropout=dropout,**kwargs)


def register_backend(warps=4):
    global WARPS
    if warps not in (2,4):
        raise ValueError('warps must be 2 or 4')
    WARPS = warps
    AttentionInterface.register(BACKEND, attention_forward)
    # Reuse HF's SDPA mask builder: padding/cache masks must not be discarded.
    AttentionMaskInterface.register(BACKEND, sdpa_mask)
    return BACKEND
