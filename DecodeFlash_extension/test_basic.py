import torch
import torch.nn.functional as F

from torch.nn.attention import (
    sdpa_kernel,
    SDPBackend,
)
from decode_attention import decode_attention
torch.manual_seed(42)
B = 1
Hq = 14
Hkv = 2
N = 1025
D = 64
q = torch.randn(
    B, Hq, 1, D,
    device="cuda",
    dtype=torch.float16,
)
k = torch.randn(
    B, Hkv, N, D,
    device="cuda",
    dtype=torch.float16,
)
v = torch.randn_like(k)
out = decode_attention(q,k,v,warps=4,splits=8,)
with sdpa_kernel(SDPBackend.MATH):
    ref = F.scaled_dot_product_attention(q,k,v,dropout_p=0.0,is_causal=False,enable_gqa=True,)
# BHND -> BNHD
ref = ref.transpose(1, 2)
torch.cuda.synchronize()
diff = out.float() - ref.float()
max_abs = diff.abs().max().item()
rel_l2 = (
    torch.linalg.vector_norm(diff)
    / torch.linalg.vector_norm(ref.float())
).item()
print("Output shape:", out.shape)
print("Reference shape:", ref.shape)
print("Output dtype:", out.dtype)
print("Max abs error:", max_abs)
print("Relative L2 error:", rel_l2)
torch.testing.assert_close(
    out,
    ref,
    atol=2e-3,
    rtol=2e-2,
)
print("PASS")