# Level 2：FlashAttention Transformer 适配性能分析

## 1. 分析目标

在Level 1 PyTorch CUDA Extension的基础上，V32 增加原生 GQA、Stride 寻址、BNHD 输出、Causal Mask、Causal Tile Skipping 和任意序列长度支持。本阶段使用 NSYS 分析整体执行时间线，使用NCU验证功能改造对 Kernel 内部性能的影响。

采集平台：NVIDIA GeForce RTX 5060 Ti，Compute Capability 12.0，36 个 SM。

## 2. NSYS 时间线分析

代表性场景：B=4，Hq=8，Hkv=2，N=4096，D=64，4 Warps。

| 测试方法 | Non-causal (ms) | Causal (ms) |
|---|---:|---:|
| V32 Contiguous | 15.500 | 8.307 |
| V32 Strided | 15.502 | 8.296 |
| SDPA Contiguous | 15.056 | 8.326 |
| SDPA Strided | 14.637 | 7.882 |

以上为五次调用对应的 GPU NVTX 投影区间耗时，并非单次 Kernel 延迟。

- **原生 GQA**：通过Query Head到KV Head的索引映射直接访问K/V，无需显式扩展KV Head。
- **原生 Stride**：消除了Level 1中非连续输入产生的三个布局转换Kernel，连续与非连续输入执行时间基本一致。
- **Causal Tile Skipping**：跳过完全无效的 KV Tile，V32 GPU投影区间耗时降低约 46.5%。
- `profile_boundary_sync` 对应采集脚本的边界同步，不应将其等待时间重复计入 GPU Kernel 耗时。

## 3. NCU 硬件性能分析

四种场景均采用 Grid=(64,8,4)，Block=(128,1,1)，D=64。

| 指标 | MHA 连续 | GQA 连续 | GQA Strided | Causal GQA Strided |
|---|---:|---:|---:|---:|
| Duration (ms) | 3.57 | 3.57 | 3.57 | 1.95 |
| Registers/Thread | 118 | 118 | 118 | 118 |
| Static Shared Memory/Block (KiB) | 16 | 16 | 16 | 16 |
| 理论 Occupancy (%) | 33.33 | 33.33 | 33.33 | 33.33 |
| 实际 Occupancy (%) | 32.53 | 32.51 | 32.51 | 32.21 |
| SM Throughput (%) | 43.48 | 43.51 | 43.49 | 40.51 |
| Memory Throughput (%) | 29.30 | 29.33 | 29.32 | 28.18 |
| DRAM Throughput (%) | 3.90 | 2.00 | 2.02 | 3.69 |
| Memory Throughput (GB/s) | 17.19 | 8.82 | 8.92 | 16.29 |
| L2 Hit Rate (%) | 97.54 | 98.74 | 98.60 | 97.48 |
| Executed IPC Active | 1.41 | 1.41 | 1.41 | 1.42 |
| Issue Slots Busy (%) | 35.17 | 35.20 | 35.19 | 33.25 |
| Local Memory Spilling Requests | 0 | 0 | 0 | 0 |

### 3.1 原生 GQA

Query Head 数量不变，因此主要矩阵乘法计算量不变，但 K/V 数据存储规模减小。相比 MHA，GQA 的 L2 命中率由 97.54% 提升至 98.74%，DRAM 实际带宽由 17.19 GB/s 降至 8.82 GB/s，降幅约 48.7%，而 Kernel 执行时间基本不变。说明 GQA 减少了 DRAM 数据访问，但当前场景并非主要受 DRAM 带宽限制。

### 3.2 原生 Stride

GQA Contiguous 与 GQA Strided 的执行时间、Occupancy、SM Throughput 和 IPC 基本一致。说明在本次测试的对齐布局下，Stride寻址未造成明显的 Kernel 性能损失，同时避免额外的布局转换开销。

### 3.3 Causal Tile Skipping

Br=64、Bc=32、N=4096 时，每个 Attention Head 的 KV Tile 遍历次数：

- Non-causal：64 × 128 = 8192。
- Causal：2 × (1 + 2 + … + 64) = 4160。
- 减少 49.22% 的 Tile 遍历次数。

Kernel 执行时间由 3.57 ms 降至 1.95 ms，延迟降低约 45.4%，加速约 1.83 倍。SM Throughput 下降 2.98 个百分点，反映单位时间计算资源利用率变化，而非总计算量的下降比例。

DRAM 实际带宽由 8.92 GB/s 增至 16.29 GB/s。根据带宽与执行时间乘积估算：

| 场景 | 估算 DRAM 总传输量 |
|---|---:|
| GQA Strided | 31.84 MB |
| Causal GQA Strided | 31.77 MB |

两者总传输量接近，带宽增加主要与执行时间缩短有关。

## 4. 当前性能瓶颈

四种场景均使用 118 个寄存器/线程，每个 SM 最多驻留 4 个 CTA（16 个 Warp），理论 Occupancy 为 33.33%，主要受寄存器资源限制。实际 Occupancy 接近理论值。

NCU 同时提示全局内存写入合并效率不足，以及计算和访存延迟隐藏方面的潜在优化空间。

## 5. 总结

Level 2保留V32原有Tensor Core计算、异步数据搬运、双缓冲和寄存器级融合机制，实现面向Transformer的功能适配。

NSYS与NCU结果表明，原生GQA减少DRAM访问，原生Stride消除额外布局转换，Causal Tile Skipping 显著减少无效计算。所测试的 GQA 和 Stride 场景未出现明显 Kernel 性能退化，满足本阶段性能验证目标。

