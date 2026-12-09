import csv
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F

from torch.nn.attention import (
    sdpa_kernel,
    SDPBackend
)
from flash_attention import flash_attention
from flash_attention import flash_attn_cuda
# ==================================================
# 1. CUDA Event 计时
# ==================================================
@torch.no_grad()
def benchmark_cuda(
    func,
    warmup=20,
    iters=100,
    repeats=3
):
    # Warmup
    for _ in range(warmup):
        func()
    torch.cuda.synchronize()
    times = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            func()
        end.record()
        end.synchronize()
        ms = start.elapsed_time(end) / iters
        times.append(ms)
    return statistics.median(times)
# ==================================================
# 2. 计算有效 TFLOPS
# ==================================================
def calculate_tflops(B, H, N, D, ms):
    flops = 4 * B * H * N * N * D
    return flops / (ms * 1e9)
# ==================================================
# 3. 单组 Shape 性能测试
# ==================================================
@torch.no_grad()
def benchmark_case(B, H, N, D):
    # 模拟 Transformer 中的原始 BNHD 布局
    shape = (B, N, H, D)
    q_base = torch.randn(
        shape,
        device="cuda",
        dtype=torch.float16
    )
    k_base = torch.randn_like(q_base)
    v_base = torch.randn_like(q_base)
    # 非连续 BHND Tensor
    q_nc = q_base.transpose(1, 2)
    k_nc = k_base.transpose(1, 2)
    v_nc = v_base.transpose(1, 2)
    # 连续 BHND Tensor
    q = q_nc.contiguous()
    k = k_nc.contiguous()
    v = v_nc.contiguous()
    assert q.is_contiguous()
    assert k.is_contiguous()
    assert v.is_contiguous()
    assert not q_nc.is_contiguous()
    assert not k_nc.is_contiguous()
    assert not v_nc.is_contiguous()
    results = []
    print(
        f"\nB={B}, H={H}, N={N}, D={D}")
    print("-" * 65)
    # 保存并打印测试结果
    def record_result(name, ms):
        tflops = calculate_tflops(
            B, H, N, D, ms)
        results.append({
            "B": B,
            "H": H,
            "N": N,
            "D": D,
            "method": name,
            "time_ms": ms,
            "TFLOPS": tflops})
        print(
            f"{name:<30} "
            f"{ms:>10.6f} ms "
            f"{tflops:>10.3f} TFLOPS")
    # ----------------------------------------------
    # V32 底层绑定接口
    # ----------------------------------------------
    for warps in [2, 4]:
        ms = benchmark_cuda(
            lambda: flash_attn_cuda.attention(
                q, k, v, warps))
        record_result(
            f"V32_raw_{warps}W",
            ms)
    # ----------------------------------------------
    # V32 Python 接口：连续输入
    # ----------------------------------------------
    for warps in [2, 4]:
        ms = benchmark_cuda(
            lambda: flash_attention(
                q, k, v, warps=warps
            )
        )
        record_result(
            f"V32_python_{warps}W",
            ms
        )
    # ----------------------------------------------
    # V32 Python 接口：非连续输入
    # ----------------------------------------------
    for warps in [2, 4]:
        ms = benchmark_cuda(
            lambda: flash_attention(
                q_nc, k_nc, v_nc,
                warps=warps))
        record_result(
            f"V32_noncontiguous_{warps}W",
            ms)
    # ----------------------------------------------
    # PyTorch SDPA Flash
    # ----------------------------------------------
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        # 连续输入
        ms = benchmark_cuda(
            lambda: F.scaled_dot_product_attention(
                q, k, v,
                dropout_p=0.0,
                is_causal=False))
        record_result(
            "SDPA_flash",
            ms)
        # 非连续输入
        ms = benchmark_cuda(
            lambda: F.scaled_dot_product_attention(
                q_nc, k_nc, v_nc,
                dropout_p=0.0,
                is_causal=False))
        record_result(
            "SDPA_flash_noncontiguous",
            ms)
    return results
# ==================================================
# 4. 批量性能测试
# ==================================================
def run_benchmark():
    torch.manual_seed(42)
    print("=" * 65)
    print("FlashAttention V32 PyTorch Extension Benchmark")
    print("=" * 65)
    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)
    print("PyTorch CUDA:", torch.version.cuda)
    print(
        "Compute capability:",
        torch.cuda.get_device_capability(0)
    )
    B = 4
    H = 8
    seq_lengths = [256, 512, 1024, 2048, 4096]
    head_dims = [32, 64, 128]
    all_results = []
    for D in head_dims:
        for N in seq_lengths:
            results = benchmark_case(
                B, H, N, D
            )
            all_results.extend(results)
    # ----------------------------------------------
    # 保存 CSV 文件
    # ----------------------------------------------
    output_path = (
        Path(__file__).resolve().parent
        / "benchmark_results.csv"
    )
    fieldnames = [
        "B",
        "H",
        "N",
        "D",
        "method",
        "time_ms",
        "TFLOPS"
    ]
    with open(
        output_path,
        "w",
        newline=""
) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_results)
    print("\n" + "=" * 65)
    print("BENCHMARK FINISHED")
    print(f"Total results: {len(all_results)}")
    print(f"CSV saved to: {output_path}")
    print("=" * 65)
# ==================================================
# 5. 程序入口
# ==================================================
if __name__ == "__main__":
    run_benchmark()