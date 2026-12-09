"""Level 2: 16 scenarios. Run under nsys with --capture-range=cudaProfilerApi.
Example: nsys profile --trace=cuda,nvtx,osrt --capture-range=cudaProfilerApi --capture-range-end=stop -o level2 python -u profile_nsys.py
"""
import argparse
from contextlib import contextmanager
import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
from flash_attention import flash_attention

CASES = [
    ('MHA', 4, 8, 8, 4096, 64, False),
    ('GQA', 4, 8, 2, 4096, 64, False),
    ('Causal_GQA', 4, 8, 2, 4096, 64, True),
    ('Qwen_prefill', 1, 14, 2, 150, 64, True),
]

@contextmanager
def nvtx(name):
    torch.cuda.nvtx.range_push(name)
    try:
        yield
    finally:
        torch.cuda.nvtx.range_pop()

@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--warmup', type=int, default=20)
    p.add_argument('--iters', type=int, default=5)
    args = p.parse_args()
    if args.warmup < 1 or args.iters < 1:
        p.error('warmup and iters must be positive')
    torch.manual_seed(42)
    print(torch.cuda.get_device_name(), torch.__version__, torch.version.cuda, flush=True)
    groups = []
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for suite, B, Hq, Hkv, N, D, causal in CASES:
            nc = tuple(torch.randn(B,N,h,D,device='cuda',dtype=torch.float16).transpose(1,2) for h in (Hq,Hkv,Hkv))
            cont = tuple(x.contiguous() for x in nc)
            methods = []
            for xs, suffix in ((cont,''),(nc,'_strided')):
                methods.append(('V32_4W'+suffix, lambda xs=xs,c=causal: flash_attention(*xs,4,c)))
                methods.append(('SDPA_flash'+suffix, lambda xs=xs,c=causal,g=Hq!=Hkv: F.scaled_dot_product_attention(*xs,dropout_p=0.,is_causal=c,enable_gqa=g).transpose(1,2).contiguous()))
            for name, fn in methods:
                for _ in range(args.warmup):
                    o = fn()
                torch.cuda.synchronize()
                assert o.shape == (B,N,Hq,D) and o.dtype == torch.float16 and o.is_contiguous()
                del o
            groups.append((f'{suite}_B{B}_Hq{Hq}_Hkv{Hkv}_N{N}_D{D}_causal{int(causal)}', methods))
        torch.cuda.synchronize()
        torch.cuda.check_error(torch.cuda.cudart().cudaProfilerStart())
        try:
            for label, methods in groups:
                with nvtx(label):
                    for name, fn in methods:
                        with nvtx(name):
                            for _ in range(args.iters):
                                fn()
                        with nvtx('profile_boundary_sync'):
                            torch.cuda.synchronize()
        finally:
            torch.cuda.synchronize()
            torch.cuda.check_error(torch.cuda.cudart().cudaProfilerStop())
    print(f'FINISHED: 16 scenarios, {16*args.iters} profiled attention calls', flush=True)

if __name__ == '__main__':
    main()
