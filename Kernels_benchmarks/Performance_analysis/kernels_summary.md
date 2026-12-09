# FlashAttention CUDA：从 CUDA Core 到 PTX MMA

## 1. 项目简介

本项目使用 CUDA C++ 从零实现非因果 Scaled Dot-Product Attention，并围绕 GPU 计算效率、数据复用、访存布局及资源占用开展逐阶段优化。项目包含V1–V32的实现与探索路线，最终选取 V11、V19、V27、V31、V32 进行统一性能测试。

核心目标是在不将完整 Attention Score 和 Probability 矩阵写入Global Memory的前提下，利用Online Softmax、Tensor Core、异步搬运和寄存器级融合提升前向计算性能。

最终版本支持多Batch、多Head，Q/K/V的布局为 `[B,H,N,d]`（当前 N=M），测试覆盖 B=4、H=8、N=256–4096、d=32/64/128。实现面向整 Tile、无 Mask、无 Dropout 的前向计算，不是完整的通用训练算子。

## 2. 基础实现思路

标准 Attention 计算为：

$$
O=\mathrm{softmax}\left(\frac{QK^T}{\sqrt{d}}\right)V
$$

传统非融合实现通过两次 GEMM 和一次 Softmax 完成计算，需要物化大小为 $BHN M$ 的中间矩阵。FlashAttention 将 Q 和 KV 分块，CTA 负责一组 Query，遍历 KV Tile，在片上维护每行最大值 $m$、归一化因子 $l$ 和未归一化输出 $a$。

对于当前 Score Tile $S_j$，更新规则为（逐行计算）：

$$m'=\max(m,\max S_j),\quad \alpha=e^{m-m'},\quad P_j=e^{S_j-m'}$$

$$l'=\alpha l+\sum P_j,\quad a'=\alpha a+P_j V_j.$$

遍历结束后输出 $O=a/l$。该方法避免在 GMEM 物化完整 S/P，保持精确 Attention 的算法语义（实际浮点结果受精度影响），但计算复杂度仍为 $O(BHNMd)$

```text
Q Tile ───────────────────────────────────────┐
KV Tile → QKᵀ → Online Softmax → PV → 更新 a,m,l │ 循环遍历 KV
                                              ┘
                              最终归一化 → O
```

## 3. 实现与优化演进

| 阶段 | 代表版本 | 核心实现与优化 |
|---|---|---|
| CUDA Core | V1 → V3 → V6 → V7 → V9 → V11 | FP32 融合、KV 复用、K Padding、Warp-per-Query、PV 四路 ILP、K 双缓冲与 Tile 调优 |
| WMMA | V12 → V13 → V19 | FP16 乘法、FP32 累加；4 Lane/Row Softmax；K 布局与 PV 累加策略 |
| 异步流水线 | V20 → V21 → V22 → V23 → V27 | FP16 输入、cp.async、KV 双缓冲、Score/P Padding |
| PTX MMA | V28 → V29 → V30 → V31 → V32 | mma.sync、ldmatrix、寄存器融合、XOR Swizzle、合并加载、Q 常驻与 SMEM 复用 |

### 3.1 CUDA Core：建立融合计算与数据复用

V1 每 CTA 处理一行 Query；V3 将多个 Query 放入同一 CTA，共享 KV Tile，并使用cp.async搬运。V6调整K的Shared Memory stride，V7将Query分配给独立 Warp，通过 Shuffle 完成行内归约，V9 使用四条独立 PV 累加链改善 ILP。V11 将 Bc 从64缩小至32，降低 K 双缓冲的资源开销。

### 3.2 WMMA：提高矩阵乘法效率

V12 将 QK/PV 转为 WMMA Tensor Core 计算，采用 FP16 操作数和 FP32 累加。V13 比较不同 Softmax 线程分工后选择4 Lane/Row；V19 保留 K 的 Row Major 物理布局，以 Column Major 解释 Kᵀ，结合独立 PV 累加策略。此阶段仍通过 SMEM 保存 Score、P 等中间结果。

### 3.3 异步流水线：重叠搬运与计算

V20 起使用 FP16 GMEM 输入；V21 使用16B cp.async 单缓冲；V22 引入 KV 双缓冲，使下一 Tile 的搬运与当前 Tile 的计算重叠。V23 调整 PV 累加策略，V27 对 Score/P 增加 Padding，缓解 Shared Memory Bank Conflict。双缓冲并非必然加速：CUDA Core 阶段 V4/V10 已观察到额外 SMEM 占用限制 CTA 驻留的负收益。

### 3.4 PTX MMA：寄存器级融合与访存布局

V28 使用 `mma.sync.aligned.m16n8k16` 和 `ldmatrix`，每 Warp 独立负责16行 Query。利用明确的 Fragment 元素映射，以4 Lane 协作处理每行 Softmax，将 Score 转为 FP16 P Fragment，直接用于 PV MMA，避免中间 Score/P/PV/O 的 SMEM 往返。

V29 对 Q/K/V 使用 XOR Swizzle（d=64 时为 `row*D+(col^((row&7)<<3))`），同时修改搬运与加载地址，改善 ldmatrix 的 Bank 分布。V30 将 K/V 相邻 Fragment 的 x2 加载合并为 x4；V31 将 Q Fragment 提前加载至寄存器并在 KV 循环中复用；V32 利用 Q 与 V 缓冲区生命周期不重叠复用 SMEM，以额外初始化同步换取资源节省。

V32 在最终多Batch/Head测试的部分较大d 负载下优于V31，但并非所有形状都更快。

## 4. 关键优化实验

以下为阶段性 NCU 结果，每行仅比较同组报告，不跨 GPU 计算加速比。历史完整输入参数及重复采样方差尚未全部核实。

| 优化 | GPU | 主要观测 |
|---|---|---|
| V2→V3 KV 复用等组合改动 | RTX 3060 | 32.89→17.90 ms，1.84× |
| V3→V4 双缓冲负优化 | RTX 3060 | SMEM 33.375→65.375 KiB，Occupancy 16.64%→8.33%，耗时增至2.93倍 |
| V6→V7 Warp 分工 | RTX 3060 Ti | Load Bank Conflict 438064→0，8.66→4.56 ms；Store Conflict 仍存在 |
| V27→V28-4W 寄存器融合等组合改动 | RTX 5060 Ti | 623.30→265.41 μs，2.35×；普通 Shared Store Wavefronts 降为0 |
| V28-4W→V29-4W Swizzle | RTX 5060 Ti | Load Bank Conflict 18350080→0，265.41→147.58 μs，1.80× |

## 5. 最终性能对比

统一平台：RTX 5060 8GB，CUDA 13.2，PyTorch 2.7.1+cu128。非因果前向 Attention，B=4、H=8。cuBLAS 基线为两次 strided batched GEMM加稳定 Softmax；SDPA 强制FLASH_ATTENTION 后端，不是独立 Dao-AILab FA2包。

为便于快速阅读，选取每种 d 的小、中、大三种序列长度（256、1024、4096），共9组，兼顾自研领先和落后的情况。单位：**ms**；粗体表示该行最低耗时。V31/V32 分别选取该形状下2W/4W中最快的配置。

| [B,H,N,M,d] | cuBLAS FP32 | cuBLAS FP16 | V11 | V19 | V27 | V31 | V32 | SDPA Flash |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [4,8,256,256,32] | 0.16095 | 0.11785 | 0.16046 | 0.06677 | 0.03998 | **0.01158** | 0.01214 | 0.01730 |
| [4,8,1024,1024,32] | 1.58784 | 1.02371 | 2.52366 | 0.83493 | 0.54676 | 0.13079 | 0.13197 | **0.12227** |
| [4,8,4096,4096,32] | 25.08304 | 16.01500 | 40.15387 | 14.09473 | 8.33610 | 1.94047 | 1.94459 | **1.86465** |
| [4,8,256,256,64] | 0.17424 | 0.12814 | 0.33225 | 0.15018 | 0.10927 | **0.02074** | 0.02146 | 0.02235 |
| [4,8,1024,1024,64] | 1.81683 | 1.05923 | 5.11726 | 2.12607 | 1.36780 | 0.24690 | 0.24518 | **0.23387** |
| [4,8,4096,4096,64] | 28.59874 | 16.14859 | 80.50780 | 31.42963 | 21.09760 | 3.71533 | 3.63673 | **3.55494** |
| [4,8,256,256,128] | 0.27830 | 0.13535 | 0.89431 | 0.32335 | 0.21476 | **0.04115** | 0.04116 | 0.04912 |
| [4,8,1024,1024,128] | 3.31168 | 1.23857 | 13.58058 | 6.08543 | 3.09840 | 0.49419 | **0.48243** | 0.51220 |
| [4,8,4096,4096,128] | 52.51255 | 19.18449 | 211.72057 | 75.59123 | 46.87021 | 7.38978 | **7.20586** | 7.58344 |

### 性能总结（完整15组形状）

- 自研最优配置相对 V11 最大加速 **29.38×**，相对cuBLAS FP16 最大加速 **10.18×**。

- 相对 SDPA Flash 的有效吞吐量达成率为 **93.49%–149.37%**，15组中9组实测耗时更低。

- 自研最高有效吞吐量 **38.15 TFLOPS**（V32-4W，N=4096，d=128）。有效吞吐量按 $4BHNMd/T$ 计算，不代表硬件峰值利用率。

- 正确性：两阶段112项自研抽样验证、105项自研性能记录及45项外部基线记录均 PASS。

  D=64

![d=64 有效吞吐量](figures/final_d64_TFLOPS.png)

D=128

![d=128 有效吞吐量](figures/final_d128_TFLOPS.png)

### 比较口径与限制

V11 全 FP32；V19 FP32 输入、内部转换 FP16；V27/V31/V32 FP16 输入及乘法、FP32 累加与输出。cuBLAS FP16 基线使用 FP32 累加和输出；SDPA 输出 FP16。不同精度、Python/C++ 调度与输出分配差异意味着上述结果是指定测试口径下的实现性能比较，而非严格同精度、纯 GPU Kernel 的对照。

## 6. 项目总结与详细资料

项目完成从基础融合、Tensor Core 到寄存器级融合的技术演进。阶段性实验表明，高 Occupancy、双缓冲或单独消除 Bank Conflict 都不必然保证高性能；优化需要综合考虑资源限制、数据依赖、访存布局与计算吞吐。详细数据见下：

- [阶段性 NCU 分析](FlashAttention_NCU_Analysis.md)

- [完整性能数据 CSV](final_performance.csv)

  
