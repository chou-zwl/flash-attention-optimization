import torch
import flash_attn_cuda

def _prepare_tensor(x):

    x = x.contiguous()

    if x.data_ptr() % 16 != 0:
        x = x.clone()

    return x
def flash_attention(q, k, v, warps=4):

    q = _prepare_tensor(q)
    k = _prepare_tensor(k)
    v = _prepare_tensor(v)

    return flash_attn_cuda.attention(
        q, k, v, warps
    )