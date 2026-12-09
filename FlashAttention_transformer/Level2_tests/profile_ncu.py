"""Level 2: one selected V32 kernel per invocation (four cases total).
Example: ncu --profile-from-start off --kernel-name regex:flashattention_v32_mma --launch-count 1 --set full -o MHA_contiguous python -u profile_ncu.py --case 1
Use --case 1, 2, 3, 4 in separate NCU invocations with distinct output names.
"""
import argparse
import torch
from flash_attention import flash_attention

# Hkv, causal, strided; all cases B=4,Hq=8,N=4096,D=64,4W.
CASES = {
    1: ('MHA_contiguous', 8, False, False),
    2: ('GQA_contiguous', 2, False, False),
    3: ('GQA_strided', 2, False, True),
    4: ('Causal_GQA_strided', 2, True, True),
}

@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case', type=int, choices=CASES, required=True)
    p.add_argument('--warmup', type=int, default=20)
    args = p.parse_args()
    if args.warmup < 1:
        p.error('warmup must be positive')
    name,Hkv,causal,strided = CASES[args.case]
    B,Hq,N,D = 4,8,4096,64
    torch.manual_seed(42)
    xs = tuple(torch.randn(B,N,h,D,device='cuda',dtype=torch.float16).transpose(1,2) for h in (Hq,Hkv,Hkv))
    if not strided:
        xs = tuple(x.contiguous() for x in xs)
    print(torch.cuda.get_device_name(), torch.__version__, torch.version.cuda, flush=True)
    print(name, 'B/Hq/Hkv/N/D:', B,Hq,Hkv,N,D, 'causal:',causal, 'strides:', [x.stride() for x in xs], flush=True)
    for _ in range(args.warmup):
        o = flash_attention(*xs,4,causal)
    torch.cuda.synchronize()
    assert o.shape == (B,N,Hq,D) and o.dtype == torch.float16 and o.is_contiguous()
    del o
    torch.cuda.check_error(torch.cuda.cudart().cudaProfilerStart())
    try:
        torch.cuda.nvtx.range_push(name)
        try:
            o = flash_attention(*xs,4,causal)
        finally:
            torch.cuda.nvtx.range_pop()
        torch.cuda.synchronize()
    finally:
        torch.cuda.check_error(torch.cuda.cudart().cudaProfilerStop())
    print('FINISHED:', name, flush=True)

if __name__ == '__main__':
    main()
