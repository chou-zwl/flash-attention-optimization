import csv
import math
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
from decode_attention import decode_attention

WARPS = [1, 2, 4, 8]
SPLITS = [1, 2, 4, 8, 16, 32, 64]
LAYOUTS = ['contiguous', 'strided']
CACHE_MODES = ['warm', 'cold']
WARMUP, REPEATS, ITERS = 10, 3, 30
RESULT_DIR = Path('results_benchmark')
DTYPE = torch.float16
CASES = ([(1, 14, 2, n, 64) for n in [128, 1024, 4096, 16384]]
         + [(b, 8, 2, n, 64) for b in [4, 16, 32] for n in [512, 4096, 16384]]
         + [(4, 8, 2, 512, 128), (4, 8, 2, 4096, 128), (4, 8, 8, 4096, 64)])
FIELDS = ['method', 'B', 'Hq', 'Hkv', 'N', 'D', 'layout', 'cache', 'warps', 'splits',
          'latency_us', 'round1_us', 'round2_us', 'round3_us', 'spread_pct', 'tflops',
          'effective_kv_gbps', 'max_abs', 'rel_l2', 'status', 'error']

def make_inputs(B, Hq, Hkv, N, D):
    q = torch.randn(B, Hq, 1, D, device='cuda', dtype=DTYPE)
    k = torch.randn(B, Hkv, N, D, device='cuda', dtype=DTYPE)
    return q, k, torch.randn_like(k)

def convert_layout(inputs, layout):
    if layout == 'contiguous':
        return tuple(x.contiguous() for x in inputs)
    return tuple(x.transpose(1, 2).contiguous().transpose(1, 2) for x in inputs)

def run_sdpa(q, k, v, scale):
    return F.scaled_dot_product_attention(
        q, k, v, dropout_p=0.0, is_causal=False, scale=scale,
        enable_gqa=True).transpose(1, 2)

def make_flush_buffer():
    props = torch.cuda.get_device_properties(0)
    l2 = getattr(props, 'L2_cache_size', 0) or 0
    size = max(256 * 1024**2, 4 * l2)
    buffer = torch.zeros(size // 4, device='cuda', dtype=torch.int32)
    torch.cuda.synchronize()
    print(f'L2 bytes: {l2}; flush buffer: {size / 1024**2:.1f} MiB')
    return buffer

def measure(fn, cache, buffer):
    for _ in range(WARMUP):
        if cache == 'cold':
            buffer.add_(1)
        out = fn()
    torch.cuda.synchronize()
    rounds = []
    for _ in range(REPEATS):
        count = ITERS if cache == 'cold' else 1
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(count)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(count)]
        if cache == 'warm':
            starts[0].record()
            for _ in range(ITERS):
                out = fn()
            ends[0].record()
        else:
            for i in range(ITERS):
                buffer.add_(1)  # Outside timed interval, same stream.
                starts[i].record()
                out = fn()
                ends[i].record()
        ends[-1].synchronize()
        rounds.append(sum(a.elapsed_time(b) * 1000 for a, b in zip(starts, ends)) / ITERS)
    latency = statistics.median(rounds)
    return latency, rounds, (max(rounds) - min(rounds)) / max(latency, 1e-12) * 100

def check_output(out, ref):
    if out.shape != ref.shape or out.dtype != DTYPE or out.device != ref.device:
        raise RuntimeError('Output shape, dtype or device mismatch')
    diff = out.float() - ref.float()
    max_abs = diff.abs().max().item()
    rel = (diff.norm() / ref.float().norm().clamp_min(1e-12)).item()
    if (not torch.isfinite(out).all().item() or rel > 3e-3
            or not torch.allclose(out, ref, atol=2e-3, rtol=2e-2)):
        raise RuntimeError(f'Correctness failed: abs={max_abs}, rel={rel}')
    return max_abs, rel

def benchmark_one(method, inputs, layout, cache, w, s, scale, ref, buffer):
    q, k, v = inputs
    B, Hq, _, D = q.shape
    Hkv, N = k.shape[1:3]
    row = dict(method=method, B=B, Hq=Hq, Hkv=Hkv, N=N, D=D, layout=layout,
               cache=cache, warps=w, splits=s, status='FAIL')
    try:
        if method == 'v11':
            def fn():
                return decode_attention(q, k, v, warps=w, splits=s, scale=scale)
        else:
            def fn():
                return run_sdpa(q, k, v, scale)
        max_abs, rel = check_output(fn(), ref)
        torch.cuda.synchronize()
        us, rounds, spread = measure(fn, cache, buffer)
        row.update(latency_us=us, round1_us=rounds[0], round2_us=rounds[1],
                   round3_us=rounds[2], spread_pct=spread,
                   tflops=4 * B * Hq * N * D / us / 1e6,
                   effective_kv_gbps=4 * B * Hkv * N * D / us / 1e3,
                   max_abs=max_abs, rel_l2=rel, status='PASS')
    except Exception as e:
        row['error'] = str(e)
    print(f"{row['status']} | {method} | B={B} H={Hq}/{Hkv} N={N} D={D} | "
          f"{layout} {cache} W={w} S={s} | {row.get('latency_us', '')} us "
          f"{row.get('error', '')}", flush=True)
    return row

def save_best_results(results):
    keys = ['B', 'Hq', 'Hkv', 'N', 'D', 'layout', 'cache']
    groups = {}
    for row in results:
        if row['status'] == 'PASS':
            groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    best = []
    for key, rows in groups.items():
        custom = [r for r in rows if r['method'] == 'v11']
        baseline = [r for r in rows if r['method'] == 'sdpa_flash']
        if not custom or not baseline:
            continue
        a = min(custom, key=lambda r: r['latency_us'])
        b = min(baseline, key=lambda r: r['latency_us'])
        best.append(dict(zip(keys, key), best_warps=a['warps'], best_splits=a['splits'],
                         v11_us=a['latency_us'], sdpa_us=b['latency_us'],
                         speedup_vs_sdpa=b['latency_us'] / a['latency_us'],
                         v11_tflops=a['tflops'], v11_effective_kv_gbps=a['effective_kv_gbps'],
                         v11_valid_configs=len(custom), v11_spread_pct=a['spread_pct'],
                         sdpa_spread_pct=b['spread_pct']))
    if best:
        with (RESULT_DIR / 'best_results.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(best[0]))
            writer.writeheader()
            writer.writerows(best)

def save_environment():
    p = torch.cuda.get_device_properties(0)
    info = (f'GPU: {p.name}\nSM count: {p.multi_processor_count}\n'
            f'Compute capability: {p.major}.{p.minor}\nTotal memory: {p.total_memory}\n'
            f'PyTorch: {torch.__version__}\nPyTorch CUDA: {torch.version.cuda}\n'
            f'Warmup: {WARMUP}\nRepeats: {REPEATS}\nIterations: {ITERS}\n'
            'CUDA Graph: disabled\nSDPA: forced FLASH_ATTENTION\n')
    print(info)
    (RESULT_DIR / 'environment.txt').write_text(info, encoding='utf-8')

@torch.inference_mode()
def main():
    torch.manual_seed(42)
    RESULT_DIR.mkdir(exist_ok=True)
    save_environment()
    buffer = make_flush_buffer()
    results = []
    configs = [('sdpa_flash', '', '')] + [('v11', w, s) for w in WARPS for s in SPLITS]
    with (RESULT_DIR / 'benchmark.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            for shape in CASES:
                scale = 1 / math.sqrt(shape[-1])
                base = make_inputs(*shape)
                ref = run_sdpa(*base, scale)
                torch.cuda.synchronize()
                for layout in LAYOUTS:
                    inputs = convert_layout(base, layout)
                    print('Input strides:', [x.stride() for x in inputs], flush=True)
                    for cache in CACHE_MODES:
                        for method, w, s in configs:
                            row = benchmark_one(method, inputs, layout, cache, w, s, scale, ref, buffer)
                            writer.writerow(row)
                            f.flush()
                            results.append(row)
                    del inputs
                del base, ref
    save_best_results(results)
    passed = sum(r['status'] == 'PASS' for r in results)
    summary = f'Total: {len(results)}\nPassed: {passed}\nFailed: {len(results)-passed}\n'
    print(summary)
    (RESULT_DIR / 'summary.txt').write_text(summary, encoding='utf-8')
    if passed != len(results) or len(results) != 1856:
        raise SystemExit(1)

if __name__ == '__main__':
    main()
