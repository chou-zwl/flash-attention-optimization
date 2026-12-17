import argparse
import torch
from transformers import AutoModelForCausalLM
from transformers_adapter import register_backends, unpadded_dynamic_cache

def parser():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='Qwen/Qwen2.5-0.5B')
    p.add_argument('--prefill-warps', type=int, default=4)
    p.add_argument('--decode-warps', type=int, default=4)
    p.add_argument('--splits', type=int, default=8)
    p.add_argument('--steps', type=int, default=32)
    return p

def load_model(a):
    register_backends(a.prefill_warps, a.decode_warps, a.splits)
    return AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float16, attn_implementation='sdpa').cuda().eval()

def prefill(model, ids):
    with unpadded_dynamic_cache():
        o = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=True, logits_to_keep=1)
    return o.past_key_values, o.logits[:, -1:]

def decode(model, token, cache, length):
    mask = torch.ones((token.shape[0], length), device=token.device, dtype=token.dtype)
    with unpadded_dynamic_cache():
        o = model(input_ids=token, attention_mask=mask, past_key_values=cache, use_cache=True, logits_to_keep=1)
    return o.past_key_values, o.logits[:, -1:]
