# Level 1 — Nsight Systems 性能分析

## 1. 环境与方法
RTX 5060 Ti 16GB，驱动 580.95.05，CUDA 13.0.88，NSYS 2025.3.2，PyTorch 2.9.1+cu130，Python 3.10.12。FP16 输入输出，B=4、H=8、4 warps。三组形状，每组五种方法，默认预热20次、采集5次。

通过 CPU NVTX 区间内的cudaLaunchKernel 与 GPU Correlation ID关联事件；GPU 投影跨度为首个 Kernel 开始至最后一个结束，除以5得到每次平均跨度。忙碌比例为 Kernel 累计时间除以跨度。Host时间为CPU NVTX 区间除以5，不包含边界同步，不等同于纯 Python 开销。

## 2. CUDA API 与执行路径
75次 Attention 调用，45次 V32、30次 SDPA、45次 elementwise copy，共120次 Kernel。连续 Raw 和 Python 均每次一个 V32；非连续 V32 每次三个 QKV copy 加一个 V32；SDPA 两种布局均每次一个 Flash Kernel。

| Name                  |   Num Calls |   Total Time (ns) |   Time (%) |
|:----------------------|------------:|------------------:|-----------:|
| cudaDeviceSynchronize |          16 |         224901965 |       98.7 |
| cudaLaunchKernel      |         120 |           2573140 |        1.1 |
| cuProfilerStart       |           1 |            236100 |        0.1 |
| cuKernelGetName       |         120 |             57380 |        0   |

16次设备同步来自15个场景边界和结束同步。同步累计224.902 ms，占API时间98.7%，主要为等待已提交GPU任务，并非额外的同等性能损失。

## 3. 分场景统计
所有时间单位为 μs，每次平均；Kernel 与 copy 次数为5次调用合计。

| shape            | method                   |   kernels |   copies |   attention_us |   copy_us |   span_us |   busy_pct |   host_us |
|:-----------------|:-------------------------|----------:|---------:|---------------:|----------:|----------:|-----------:|----------:|
| B4_H8_N256_D64   | V32_raw_4W               |         5 |        0 |         22.432 |     0     |    92.203 |     24.329 |   150.792 |
| B4_H8_N256_D64   | V32_python_4W            |         5 |        0 |         21.523 |     0     |    65.305 |     32.958 |    95.381 |
| B4_H8_N256_D64   | V32_noncontiguous_4W     |        20 |       15 |         21.83  |    15.258 |   285.916 |     12.972 |   316.506 |
| B4_H8_N256_D64   | SDPA_flash               |         5 |        0 |         15.629 |     0     |   153.572 |     10.177 |   216.409 |
| B4_H8_N256_D64   | SDPA_flash_noncontiguous |         5 |        0 |         15.597 |     0     |   138.103 |     11.293 |   175.185 |
| B4_H8_N4096_D64  | V32_raw_4W               |         5 |        0 |       2950.41  |     0     |  2951.57  |     99.961 |    67.774 |
| B4_H8_N4096_D64  | V32_python_4W            |         5 |        0 |       2954.35  |     0     |  2955.49  |     99.961 |    76.346 |
| B4_H8_N4096_D64  | V32_noncontiguous_4W     |        20 |       15 |       2980.3   |   290.921 |  3277.03  |     99.823 |   324.021 |
| B4_H8_N4096_D64  | SDPA_flash               |         5 |        0 |       2926.52  |     0     |  2927.56  |     99.964 |   171.018 |
| B4_H8_N4096_D64  | SDPA_flash_noncontiguous |         5 |        0 |       2926.62  |     0     |  2927.73  |     99.962 |   115.564 |
| B4_H8_N4096_D128 | V32_raw_4W               |         5 |        0 |       5947.13  |     0     |  5948.18  |     99.982 |    37.429 |
| B4_H8_N4096_D128 | V32_python_4W            |         5 |        0 |       5946.33  |     0     |  5947.53  |     99.98  |    48.096 |
| B4_H8_N4096_D128 | V32_noncontiguous_4W     |        20 |       15 |       5949.07  |   567.383 |  6523.52  |     99.892 |   169.15  |
| B4_H8_N4096_D128 | SDPA_flash               |         5 |        0 |       6294.96  |     0     |  6296.26  |     99.979 |   134.196 |
| B4_H8_N4096_D128 | SDPA_flash_noncontiguous |         5 |        0 |       6298.68  |     0     |  6300.08  |     99.978 |   104.242 |

![Kernel time](figures/kernel.png)

长序列连续 Raw 与 Python Kernel 耗时差异约0.13%以内；Host 提交时间分别增加约8.57、10.67 μs，短序列反向变化。

## 4. 布局转换
| shape            |   copy_us |   attention_us |   copy_share_pct |   logical_GB_s |
|:-----------------|----------:|---------------:|-----------------:|---------------:|
| B4_H8_N256_D64   |    15.258 |          21.83 |           41.139 |        412.349 |
| B4_H8_N4096_D64  |   290.921 |        2980.3  |            8.893 |        346.016 |
| B4_H8_N4096_D128 |   567.383 |        5949.07 |            8.707 |        354.833 |

![Copy share](figures/copy.png)

QKV FP16逻辑读写量为12BHND字节；有效带宽不是实际DRAM带宽。Copy 复杂度 O(BHND)，Attention 为 O(BHN²D)。短序列 copy 占41.1%，长序列约8.7–8.9%。Level 2原生 stride 的目标是消除三个copy。

## 5. GPU 时间线与性能差异
![Busy ratio](figures/busy.png)

短序列 SDPA 平均 Kernel 15.629 μs，五次跨度767.861 μs，平均相邻间隔172.43 μs；长序列 D64 Kernel 2926.516 μs，平均间隔约1.30 μs。短序列呈现提交间隔主导特征，长序列几乎连续执行。忙碌比例不是SM利用率或occupancy。

| Shape | SDPA/V32 Python 纯 Kernel | SDPA/V32 Python 投影跨度 |
|---|---:|---:|
| B4_H8_N256_D64 | 0.726 | 2.352 |
| B4_H8_N4096_D64 | 0.991 | 0.991 |
| B4_H8_N4096_D128 | 1.059 | 1.059 |

短序列 V32 Kernel 本身较慢，但采集期间 GPU 投影跨度较短；长序列 D128 的优势来自 Kernel 执行时间差异。SDPA 非连续输入没有额外 copy，Kernel 时间近似不变。

## 6. 结论
连续输入封装未引入额外GPU Kernel；非连续输入转换是明确的额外成本。
