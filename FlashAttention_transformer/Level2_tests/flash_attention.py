import torch
from pathlib import Path 
from torch.utils.cpp_extension import load
ROOT =Path(__file__).resolve().parent
CSRC=ROOT/"csrc"

flash_attn_cuda = load(
    name="flash_attn_cuda",
    sources=[
        str(CSRC / "binding.cpp"),
        str(CSRC / "flash_forward.cu"),
        str(CSRC / "v32.cu"),
    ],
    extra_cflags=["-O3"],
    extra_cuda_cflags=[
        "-O3",
        "-lineinfo",
        "--ptxas-options=-v",
    ],
    verbose=True,)

def flash_attention(q, k, v, warps=4, causal=False):
    return flash_attn_cuda.attention(
        q,k,v,
        warps,
        causal
    )