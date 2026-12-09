"""Level 1: Nsight Systems profiling for the FP16-output V32 extension."""
import argparse
from contextlib import contextmanager

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from flash_attention import flash_attention, flash_attn_cuda

SHAPES = [(4, 8, 256, 64), (4, 8, 4096, 64), (4, 8, 4096, 128)]


@contextmanager
def nvtx_range(name):
    torch.cuda.nvtx.range_push(name)
    try:
        yield
    finally:
        torch.cuda.nvtx.range_pop()


def prepare_case(B, H, N, D):
    # BNHD -> non-contiguous BHND; contiguous copies share the same values.
    q_base = torch.randn((B, N, H, D), device='cuda', dtype=torch.float16)
    k_base = torch.randn_like(q_base)
    v_base = torch.randn_like(q_base)
    q_nc, k_nc, v_nc = (x.transpose(1, 2) for x in (q_base, k_base, v_base))
    q, k, v = (x.contiguous() for x in (q_nc, k_nc, v_nc))
    assert all(x.is_contiguous() and x.data_ptr() % 16 == 0 for x in (q, k, v))
    assert all(not x.is_contiguous() for x in (q_nc, k_nc, v_nc))
    return [
        ('V32_raw_4W', lambda: flash_attn_cuda.attention(q, k, v, 4)),
        ('V32_python_4W', lambda: flash_attention(q, k, v, warps=4)),
        ('V32_noncontiguous_4W', lambda: flash_attention(q_nc, k_nc, v_nc, warps=4)),
        ('SDPA_flash', lambda: F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)),
        ('SDPA_flash_noncontiguous', lambda: F.scaled_dot_product_attention(q_nc, k_nc, v_nc, dropout_p=0.0, is_causal=False)),
    ]


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--warmup', type=int, default=20)
    parser.add_argument('--iters', type=int, default=5)
    args = parser.parse_args()
    if args.warmup < 1 or args.iters < 1:
        parser.error('--warmup and --iters must be positive')
    torch.manual_seed(42)
    print('GPU:', torch.cuda.get_device_name(0), flush=True)
    print('PyTorch:', torch.__version__, flush=True)
    print('CUDA:', torch.version.cuda, flush=True)
    cases = [(f'B{B}_H{H}_N{N}_D{D}', (B,H,N,D), prepare_case(B,H,N,D))
             for B,H,N,D in SHAPES]

    # Force the same SDPA backend as the original Level 1 benchmark.
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        # All input preparation, JIT loading and warmup precede capture.
        for label, (B,H,N,D), methods in cases:
            for name, func in methods:
                for _ in range(args.warmup):
                    out = func()
                    assert out.shape == (B,H,N,D) and out.dtype == torch.float16
                    del out
                torch.cuda.synchronize()
                print(f'Warmup complete: {label}/{name}', flush=True)
        torch.cuda.synchronize()
        print('Starting profiler capture', flush=True)
        torch.cuda.check_error(torch.cuda.cudart().cudaProfilerStart())
        try:
            for label, _, methods in cases:
                with nvtx_range(label):
                    for name, func in methods:
                        with nvtx_range(name):
                            for _ in range(args.iters):
                                func()
                        # Deliberate boundary sync, outside method NVTX range.
                        # No synchronization between individual calls.
                        with nvtx_range('profile_boundary_sync'):
                            torch.cuda.synchronize()
        finally:
            torch.cuda.synchronize()
            torch.cuda.check_error(torch.cuda.cudart().cudaProfilerStop())
    print(f'Capture complete: {len(cases)*5} scenarios, '
          f'{len(cases)*5*args.iters} attention calls', flush=True)


if __name__ == '__main__':
    main()
