import math
from pathlib import Path
import torch
from torch.utils.cpp_extension import load

ROOT = Path(__file__).resolve().parent
CSRC = ROOT / "csrc"
_decode_cuda = load(
    name="decode_attention_cuda",
    sources=[
        str(CSRC / "binding.cpp"),
        str(CSRC / "decode_forward.cu"),
        str(CSRC / "decode_v11_model.cu"),
    ],
    extra_cflags=[
        "-O3",
        "-std=c++17",
    ],
    extra_cuda_cflags=[
        "-O3",
        "-std=c++17",
        "-lineinfo",
        "-Xptxas=-v",
    ],
    verbose=True,
)
def decode_attention(q,k,v,warps=4,splits=8,scale=None,):
    if scale is None:
        scale = 1.0 / math.sqrt(q.shape[-1])
    return _decode_cuda.decode_forward(q,k,v,warps,splits,scale,)