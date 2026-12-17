"""Unified DecodeFlash V1-V11 + forced Flash SDPA benchmark (Linux/CUDA)."""
import argparse
import csv
import ctypes as ct
import hashlib
import math
from pathlib import Path
import statistics
import subprocess
import sys

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

ROOT = Path(__file__).resolve().parent
VERSIONS = {"V1": 1, "V2": 2, "V3": 3, "V4": 4, "V5": 5, "V6": 6,
            "V7": 7, "V8A": 8, "V8B": 80, "V9": 9, "V10": 10, "V11": 11}
BASELINE = "SDPA_FLASH"
SHAPE_FIELDS = ("B", "Hq", "Hkv", "Nkv", "D")
FIELDS = (*SHAPE_FIELDS, "gpu", "cache", "version", "warps", "splits", "status",
          "max_abs", "rel_l2", "latency_us", "min_round_us", "max_round_us", "TFLOPS",
          "logical_KV_GBps", "unique_KV_GBps", "workspace_bytes", "speedup_vs_sdpa", "error")


def default_shapes():
    # Single-head cases are necessary for native V1/V2; never emulate multi-head launches.
    for n in (128, 1024, 4096, 16384):
        yield 1, 1, 1, n, 64
    for n in (128, 1024, 4096, 16384):
        yield 1, 14, 2, n, 64
    for b in (4, 16, 32):
        for n in (512, 4096, 16384):
            yield b, 8, 2, n, 64
    for n in (512, 4096):
        yield 4, 8, 2, n, 128
    yield 4, 8, 8, 4096, 64


def shape_arg(value):
    try:
        shape = tuple(map(int, value.split(",")))
        b, h, hk, n, d = shape
        if min(shape) <= 0 or h % hk or d not in (64, 128) or b > 65535:
            raise ValueError
    except ValueError:
        raise argparse.ArgumentTypeError("shape must be B,Hq,Hkv,Nkv,D; positive, Hq divisible by Hkv, D=64/128, B<=65535") from None
    return shape


def int_list(value):
    try:
        result = list(dict.fromkeys(map(int, value.split(","))))
        if not result or min(result) < 1:
            raise ValueError
        return result
    except ValueError:
        raise argparse.ArgumentTypeError("expected comma-separated positive integers") from None


def version_list(value):
    names = list(dict.fromkeys(s.strip().upper() for s in value.split(",")))
    if not names or any(n not in (*VERSIONS, BASELINE) for n in names):
        raise argparse.ArgumentTypeError("expected V1,...,V8a,V8b,...,V11,SDPA_FLASH")
    return names


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--versions", type=version_list, default=[*VERSIONS, BASELINE])
    p.add_argument("--shape", type=shape_arg, action="append", help="B,Hq,Hkv,Nkv,D; repeat to select multiple cases")
    p.add_argument("--warps", type=int_list, default=[1, 2, 4, 8])
    p.add_argument("--splits", type=int_list, default=[1, 8, 32])
    p.add_argument("--cache", choices=("warm", "cold", "both"), default="cold")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--nvcc", default="nvcc")
    p.add_argument("--output", type=Path, default=ROOT / "results" / "decode_benchmark.csv")
    p.add_argument("--max-abs", type=float, default=0.002)
    p.add_argument("--rel-l2", type=float, default=0.001)
    args = p.parse_args()
    if any(w not in (1, 2, 4, 8) for w in args.warps):
        p.error("--warps supports 1,2,4,8")
    if max(args.splits) > 65535 or args.warmup < 0 or min(args.iters, args.repeats) < 1:
        p.error("invalid split or timing parameters")
    if not (math.isfinite(args.max_abs) and math.isfinite(args.rel_l2) and args.max_abs >= 0 and args.rel_l2 >= 0):
        p.error("error thresholds must be finite and nonnegative")
    return args


def load_launcher(nvcc, capability):
    arch = f"sm_{capability[0]}{capability[1]}"
    compiler = subprocess.check_output([nvcc, "--version"])
    digest = hashlib.sha256(compiler + arch.encode())
    for path in sorted([*ROOT.glob("*.cu"), *ROOT.glob("*.cuh")]):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    build = ROOT / ".bench_build"
    build.mkdir(exist_ok=True)
    library = build / f"decode_{arch}_{digest.hexdigest()[:12]}.so"
    if not library.exists():
        cmd = [nvcc, "-O3", "-std=c++17", f"-arch={arch}", "--shared", "-Xcompiler", "-fPIC",
               str(ROOT / "bench_launch.cu"), "-o", str(library)]
        print("Build:", " ".join(cmd), file=sys.stderr, flush=True)
        try:
            subprocess.run(cmd, check=True)
        except BaseException:
            library.unlink(missing_ok=True)
            raise
    lib = ct.CDLL(str(library))
    lib.bench_prepare.argtypes = [ct.c_int] * 8
    lib.bench_prepare.restype = ct.c_int
    lib.bench_launch.argtypes = [ct.c_int] * 8 + [ct.c_void_p] * 8
    lib.bench_launch.restype = ct.c_int
    lib.bench_error.argtypes = [ct.c_int]
    lib.bench_error.restype = ct.c_char_p
    lib.bench_set_device.argtypes = [ct.c_int]
    lib.bench_set_device.restype = ct.c_int
    lib.bench_l2_bytes.argtypes = []
    lib.bench_l2_bytes.restype = ct.c_int
    return lib


def configurations(version, args):
    if version == BASELINE:
        yield None, None
    elif version == "V1":
        yield 1, 1
    else:
        splits = [1] if version in ("V2", "V3") else args.splits
        for w in args.warps:
            for s in splits:
                yield w, s


def supported(version, shape, w, s):
    b, h, hk, n, d = shape
    if version == BASELINE:
        return True
    if version == "V1" and d != 64:
        return False
    if version in ("V1", "V2") and (b, h, hk) != (1, 1, 1):
        return False
    if VERSIONS[version] >= 5 and h // hk > 8:
        return False
    if s > n:
        return False
    if version == "V6" and w * (64*d + 256 + 512 + 32 + 32*(d+2)) > 49152:
        return False
    return True


def reference(q, k, v):
    # FP64 reference, no materialized GQA KV repetition.
    b, h, _, d = q.shape
    hk = k.shape[1]
    qg = q.double().reshape(b, hk, h // hk, d)
    scores = (qg @ k.double().transpose(-1, -2)) / math.sqrt(d)
    return (scores.softmax(dim=-1) @ v.double()).reshape(b, h, 1, d)


def measure(call, flush, args, cache):
    for _ in range(args.warmup):
        call()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(args.repeats):
        total = 0.0
        for _ in range(args.iters):
            if cache == "cold":
                flush.add_(1)
            start.record()
            call()
            end.record()
            end.synchronize()
            total += start.elapsed_time(end) * 1000.0
        times.append(total / args.iters)
    return statistics.median(times), min(times), max(times)


def test_case(lib, version, shape, w, s, cache, q, k, v, ref, flush, args, gpu):
    b, h, hk, n, d = shape
    row = dict(zip(SHAPE_FIELDS, shape), gpu=gpu, cache=cache, version={"V8A": "V8a", "V8B": "V8b"}.get(version, version),
               warps=w, splits=s)
    if not supported(version, shape, w, s):
        return dict(row, status="SKIP", error="unsupported native shape or launch configuration")
    if version == BASELINE:
        def call():
            return F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0,
                                                  is_causal=False, enable_gqa=(h != hk))
    else:
        cfg = (VERSIONS[version], *shape, w, s)
        code = lib.bench_prepare(*cfg)
        if code:
            return dict(row, status="SKIP" if code == -1 else "ERROR", error=lib.bench_error(code).decode())
        out = torch.empty_like(q)
        # Preallocate split state only for V4+; no allocation in custom timed launches.
        if VERSIONS[version] >= 4:
            m = torch.empty((b, h, s), device=q.device, dtype=torch.float32)
            l = torch.empty_like(m)
            a = torch.empty((b, h, s, d), device=q.device, dtype=torch.float32)
            workspace = (m.numel() + l.numel() + a.numel()) * 4
            state = (m.data_ptr(), l.data_ptr(), a.data_ptr())
        else:
            workspace = 0
            state = (None, None, None)
        row["workspace_bytes"] = workspace
        launch_args = (*cfg, q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(), *state,
                       torch.cuda.current_stream(q.device).cuda_stream)
        def call():
            code = lib.bench_launch(*launch_args)
            if code:
                raise RuntimeError(lib.bench_error(code).decode())
            return out
    try:
        result = call()
    except RuntimeError as exc:
        # Flash SDPA may reject a shape: never silently fall back to another backend.
        if version == BASELINE:
            return dict(row, status="ERROR", error=str(exc))
        raise
    torch.cuda.synchronize()
    err = result.double() - ref
    ma = err.abs().max().item()
    rel = (err.norm() / ref.norm().clamp_min(1e-15)).item()
    ok = bool(torch.isfinite(result).all().item()) and ma <= args.max_abs and rel <= args.rel_l2
    row.update(max_abs=ma, rel_l2=rel, status="PASS" if ok else "FAIL")
    del result, err
    if not ok:
        return row
    us, low, high = measure(call, flush, args, cache)
    if not math.isfinite(us) or us <= 0:
        return dict(row, status="ERROR", error="invalid CUDA event time")
    flops = 4*b*h*n*d
    logical = 4*b*h*n*d  # FP16 K+V bytes counting per query head
    unique = 4*b*hk*n*d  # FP16 K+V bytes counting each KV head once
    return dict(row, latency_us=us, min_round_us=low, max_round_us=high,
                TFLOPS=flops/(us*1e6), logical_KV_GBps=logical/(us*1e3),
                unique_KV_GBps=unique/(us*1e3))


def best_rows(rows):
    best = {}
    for row in rows:
        if row["status"] != "PASS":
            continue
        key = tuple(row[k] for k in (*SHAPE_FIELDS, "gpu", "cache", "version"))
        if key not in best or row["latency_us"] < best[key]["latency_us"]:
            best[key] = row
    return best.values()


@torch.inference_mode()
def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    torch.cuda.set_device(args.device)
    device = torch.device("cuda", args.device)
    prop = torch.cuda.get_device_properties(device)
    lib = load_launcher(args.nvcc, (prop.major, prop.minor)) if any(v != BASELINE for v in args.versions) else None
    if lib:
        code = lib.bench_set_device(args.device)
        if code:
            raise RuntimeError(lib.bench_error(code).decode())
    modes = ["warm", "cold"] if args.cache == "both" else [args.cache]
    l2 = lib.bench_l2_bytes() if lib else (getattr(prop, "L2_cache_size", 0) or getattr(prop, "l2_cache_size", 0) or 0)
    flush_bytes = max(256*1024**2, 4*l2) if "cold" in modes else 0
    flush = torch.zeros(flush_bytes // 4, device=device, dtype=torch.int32) if flush_bytes else None
    print(f"GPU={prop.name}, torch={torch.__version__}, CUDA={torch.version.cuda}, flush_bytes={flush_bytes}", file=sys.stderr)
    print(f"warmup={args.warmup}, repeats={args.repeats}, iters={args.iters}, seed={args.seed}, max_abs={args.max_abs}, rel_l2={args.rel_l2}", file=sys.stderr)
    cases = list(dict.fromkeys(args.shape or list(default_shapes())))
    # Baseline first so it is available for speedup calculation in each shape/cache group.
    versions = ([BASELINE] if BASELINE in args.versions else []) + [v for v in args.versions if v != BASELINE]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    best_path = args.output.with_name(args.output.stem + "_best.csv")
    failed = False
    with args.output.open("w", newline="", encoding="utf-8") as full_file, best_path.open("w", newline="", encoding="utf-8") as best_file:
        writer = csv.DictWriter(full_file, fieldnames=FIELDS)
        best_writer = csv.DictWriter(best_file, fieldnames=FIELDS)
        writer.writeheader()
        best_writer.writeheader()
        for shape in cases:
            b, h, hk, n, d = shape
            torch.manual_seed(args.seed)
            q = torch.randn((b, h, 1, d), device=device, dtype=torch.float16)
            k = torch.randn((b, hk, n, d), device=device, dtype=torch.float16)
            v = torch.randn_like(k)
            ref = reference(q, k, v)
            for cache in modes:
                rows = []
                baseline_us = None
                for version in versions:
                    for w, s in configurations(version, args):
                        # Each candidate gets the exact same input tensors and reference.
                        with sdpa_kernel(SDPBackend.FLASH_ATTENTION) if version == BASELINE else torch.inference_mode():
                            row = test_case(lib, version, shape, w, s, cache, q, k, v, ref, flush, args, prop.name)
                        rows.append(row)
                        if version == BASELINE and row["status"] == "PASS":
                            baseline_us = row["latency_us"]
                        if baseline_us is not None and row["status"] == "PASS":
                            row["speedup_vs_sdpa"] = baseline_us / row["latency_us"]
                        writer.writerow(row)
                        full_file.flush()
                        failed |= row["status"] in ("FAIL", "ERROR")
                        if row["status"] != "SKIP":
                            print(f"{shape} {cache} {version} W={w} S={s}: {row['status']} {row.get('latency_us', '')}", file=sys.stderr, flush=True)
                best_writer.writerows(best_rows(rows))
                best_file.flush()
            del q, k, v, ref
    print(f"Results: {args.output}\nBest configurations: {best_path}", file=sys.stderr)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
