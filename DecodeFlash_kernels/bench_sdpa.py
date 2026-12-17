"""Decode SDPA Flash baseline; run on the same GPU as bench.cu."""
import csv
import math
import statistics
import sys

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

WARMUP = 10
REPEATS = 3
ITERS = 30


def shapes():
    for n in (128, 1024, 4096, 16384):
        yield 1, 14, 2, n, 64
    for b in (4, 16, 32):
        for n in (512, 4096, 16384):
            yield b, 8, 2, n, 64
    for n in (512, 4096):
        yield 4, 8, 2, n, 128
    yield 4, 8, 8, 4096, 64


def reference(q, k, v):
    # FP64 reference, grouped without physically repeating KV.
    b, h, _, d = q.shape
    hk, n = k.shape[1:3]
    qg = q.double().reshape(b, hk, h // hk, d)
    kd, vd = k.double(), v.double()
    scores = (qg @ kd.transpose(-1, -2)) / math.sqrt(d)
    return (scores.softmax(dim=-1) @ vd).reshape(b, h, 1, d)


@torch.inference_mode()
def test(shape, flush):
    b, h, hk, n, d = shape
    torch.manual_seed(1234)
    q = torch.randn((b, h, 1, d), device='cuda', dtype=torch.float16)
    k = torch.randn((b, hk, n, d), device='cuda', dtype=torch.float16)
    v = torch.randn_like(k)

    def call():
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=None, dropout_p=0.0,
            is_causal=False, enable_gqa=(h != hk),
        )

    row = dict(zip(('B', 'Hq', 'Hkv', 'Nkv', 'D'), shape))
    row.update(version='SDPA_FLASH', warps='', splits='')
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        try:
            out = call()
            torch.cuda.synchronize()
        except RuntimeError as exc:
            print(f'{shape}: Flash call failed: {exc}', file=sys.stderr)
            return dict(row, status='ERROR', error=str(exc))

        ref = reference(q, k, v)
        err = out.double() - ref
        ma = err.abs().max().item()
        rel = (err.norm() / ref.norm().clamp_min(1e-15)).item()
        ok = bool(torch.isfinite(out).all().item()) and ma <= 0.002 and rel <= 0.001
        row.update(max_abs=ma, rel_l2=rel, status='PASS' if ok else 'FAIL')
        del ref, err
        if not ok:
            return row

        for _ in range(WARMUP):
            out = call()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        times = []
        for _ in range(REPEATS):
            total = 0.0
            for _ in range(ITERS):
                flush.add_(1)
                start.record()
                out = call()
                end.record()
                end.synchronize()
                total += start.elapsed_time(end) * 1000.0
            times.append(total / ITERS)

    us = statistics.median(times)
    flops = 4 * b * h * n * d
    unique = 4 * b * hk * n * d
    row.update(latency_us=us, TFLOPS=flops / (us * 1e6),
               logical_KV_GBps=flops / (us * 1e3),
               unique_KV_GBps=unique / (us * 1e3),
               workspace_bytes='', min_round_us=min(times),
               max_round_us=max(times))
    return row


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required')
    prop = torch.cuda.get_device_properties(0)
    l2 = getattr(prop, 'L2_cache_size', None)
    if l2 is None:
        l2 = getattr(prop, 'l2_cache_size', None)
    if l2 is None:
        # Optional explicit L2 size in MiB when PyTorch does not expose it.
        if len(sys.argv) != 2:
            raise RuntimeError('L2 size unavailable; pass L2 size in MiB as argument')
        l2 = int(sys.argv[1]) * 1024**2
    flush_bytes = max(256 * 1024**2, 4 * l2)
    flush = torch.zeros(flush_bytes // 4, device='cuda', dtype=torch.int32)
    print(f'GPU={prop.name}, torch={torch.__version__}, CUDA={torch.version.cuda}, flush_bytes={flush_bytes}', file=sys.stderr)
    fields = 'B Hq Hkv Nkv D version warps splits max_abs rel_l2 status latency_us TFLOPS logical_KV_GBps unique_KV_GBps workspace_bytes min_round_us max_round_us error'.split()
    writer = csv.DictWriter(sys.stdout, fieldnames=fields)
    writer.writeheader()
    failed = False
    for shape in shapes():
        row = test(shape, flush)
        writer.writerow(row)
        sys.stdout.flush()
        failed |= row['status'] != 'PASS'
    return int(failed)


if __name__ == '__main__':
    sys.exit(main())
