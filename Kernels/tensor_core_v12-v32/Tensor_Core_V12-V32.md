# FlashAttention Tensor Core 优化历程（V12–V32）

## 1. 概述

在 CUDA Core 阶段之后，引入 WMMA Tensor Core，逐步优化 Softmax 线程分工、Shared Memory 布局、异步搬运流水线，并最终使用 PTX MMA 和 ldmatrix 实现寄存器级融合。Tensor Core 乘法采用 FP16、累加及输出采用FP32；V20 起 GMEM 输入也改为FP16。

```mermaid
flowchart TD
 V12 --> V13
 V12 --> V14
 V12 --> V15
 V13 --> V16
 V13 --> V17 --> V18 --> V19
 V13 --> V19
 V19 --> V20 --> V21 --> V22 --> V23 --> V27 --> V28 --> V29 --> V30 --> V31 --> V32
 V23 -.探索.-> TMA[V24/V25 TMA 暂停]
 classDef main fill:#dcfce7,stroke:#16a34a,color:#14532d
 class V12,V13,V19,V20,V21,V22,V23,V27,V28,V29,V30,V31 main
```

图为技术演进示意，非 Git 历史；V26 缺源码，未绘入。V24/V25 的具体继承关系未核实。

## 2. 版本汇总

| 版本 | 优化内容 | 定位 |
|---|---|---|
| V12 | WMMA 16×16×16；FP32 输入转 FP16；SMEM 中间结果 | 基础主线 |
| V13 | 4 Lane/Row Softmax，Warp Shuffle 归约 | 主线 |
| V14 | 32 Lane/Row Softmax | 参数实验 |
| V15 | 16 Lane/Row Softmax | 参数实验 |
| V16 | Score/PV Workspace 复用，节省 4 KiB | 资源实验 |
| V17 | 预缩放历史 O，WMMA 直接累加 PV，删除独立 PV 缓冲 | 累加策略实验 |
| V18 | K 保持 Row Major，以 Column Major 解释 Kᵀ | 布局优化基础 |
| V19 | V13 独立 PV 累加 + V18 K 布局 | 主线 |
| V20 | FP16 GMEM 输入 + 直接累加历史 O | 技术过渡 |
| V21 | K/V 16B cp.async 单缓冲 | 主线 |
| V22 | K/V 异步双缓冲 | 主线 |
| V23 | 恢复独立 PV 累加，保留双缓冲 | 技术过渡 |
| V24 | TMA 探索（用户说明） | 暂停 |
| V25 | TMA 探索（用户说明） | 暂停 |
| V26 | 缺少源码，具体改动待确认 | 待确认 |
| V27 | Score FP32 stride 36、P FP16 stride 40 | 主线 |
| V28 | PTX MMA、ldmatrix、Warp 独立计算、寄存器融合 | 核心主线 |
| V29 | Q/K/V XOR Swizzle | 核心主线 |
| V30 | K/V ldmatrix.x4 合并加载 | 主线过渡 |
| V31 | Q Fragment 寄存器常驻 | 当前性能终点 |
| V32 | Q/V Shared Memory 生命周期复用 | 资源实验 |

## 3. WMMA 阶段（V12–V19）

V12 使用 Br=Bc=32、d=64、128 threads，QK 和 PV 由 WMMA 计算，Score/P/PV/O 保存在 SMEM。V13–V15 探索 Softmax 的 Lane 分工。

| 版本 | Lane/Row | 每 Lane Score 数 | 每次归约 Shuffle 轮数 | RTX 3090 耗时(ms) |
|---|---:|---:|---:|---:|
| V12 | 1 | 32 | 0 | 1.1067 |
| V13 | 4 | 8 | 2 | 0.7564 |
| V14 | 32 | 1 | 5 | 0.9988 |
| V15 | 16 | 2 | 4 | 0.8001 |

V13 相对 V12 加速 1.463×。4 Lane/Row 在该测试中表现最佳。

V16 复用 Score/PV 空间；V17 删除 PV 缓冲但需加载历史 O 到 accumulator；V18 避免 K 的物理转置写入，为连续异步搬运奠定基础；V19 结合 V13 的 PV 策略与 V18 的 K 布局。

```mermaid
flowchart LR
 A[Row Major K] --> B[相同物理数据]
 B --> C[Column Major K transpose]
 C --> D[WMMA QK]
```

| 版本 | Shared Memory (KiB) | Registers/thread | 耗时(ms) |
|---|---:|---:|---:|
| V13 | 34.375 | 56 | 0.6483 |
| V16 | 30.375 | 56 | 0.6587 |
| V17 | 26.375 | 56 | 0.6877 |
| V18 | 26.375 | 56 | 0.6260 |
| V19 | 34.375 | 56 | 0.6066 |

V19 相对同轮 V13 加速 1.069×。资源占用最小并不意味着性能最好。

## 4. 异步搬运阶段（V20–V23）

V20 改用 FP16 输入并恢复直接累加；V21 使用 cp.async 单缓冲，发出请求后立即等待；V22 引入 KV 双缓冲，使下一 Tile 搬运与当前 Tile 计算重叠；V23 恢复独立 PV 累加。V20 同时改变两项机制，不能单独归因于 FP16 输入。

```text
单缓冲： [Load0][Compute0][Load1][Compute1]
双缓冲： [Load0][Compute0][Compute1][Compute2]
                [Load1]   [Load2]
```

| 版本 | RTX 3090 耗时(ms) | 相对 cuBLAS 加速比 |
|---|---:|---:|
| cuBLAS | 0.63816 | 1.000 |
| V18 | 0.90795 | 0.703 |
| V19 | 0.72871 | 0.876 |
| V20 | 0.64703 | 0.986 |
| V21 | 0.54630 | 1.168 |
| V22 | 0.53139 | 1.201 |

V21/V22 超过本轮两次 SGEMM + stable softmax 基线（非官方融合 FlashAttention）。V19→V22 加速 1.371×。缺少 V22/V23 同轮对比。

## 5. TMA 探索及 Padding（V24–V27）

V24/V25 尝试 TMA，但用户认为收益不足，暂时停止该路线，继续 cp.async。V25 实测略快于 V23，不能表述为 TMA 完全无收益或普遍不适用。V24–V26 未提供源码，具体差异待补充。

V27 基于 V23，将 Score stride 从32改为36、P stride 从32改为40，共增加1 KiB SMEM，旨在缓解 Bank Conflict。

| 版本 | RTX 5060 Ti 耗时(ms) | 相对 V23 加速比 |
|---|---:|---:|
| V23 | 0.77473 | 1.000 |
| V25 | 0.73376 | 1.056 |
| V26 | 0.70512 | 1.099 |
| V27 | 0.57467 | 1.348 |

## 6. PTX MMA 与寄存器级融合（V28–V29）

V28 不只是替换 WMMA 指令，而是重构 Warp 任务划分。每 Warp 独立负责16行 Q，使用 mma.sync.m16n8k16、ldmatrix、4 Lane/Row Softmax，直接将 FP32 Score 打包成 FP16 P Fragment，再执行 PV MMA。O、m、l 寄存器常驻，取消中间 Score/P/PV/O 的 SMEM 往返。支持2/4 Warp 配置，Br=32/64，Bc=32，d=64。

```mermaid
flowchart LR
 subgraph WMMA[V27]
 A[QK] --> B[SMEM Score] --> C[Softmax] --> D[SMEM P] --> E[PV] --> F[SMEM PV/O]
 end
 subgraph MMA[V28]
 G[QK MMA] --> H[REG Score] --> I[Register Softmax] --> J[REG P] --> K[PV MMA] --> L[REG O]
 end
```

V29 对 Q/K/V 使用 XOR Swizzle：`row * D + (col ^ ((row & 7) << 3))`。同时调整 cp.async 写入和 ldmatrix 读取地址，保持16B对齐，不增加 SMEM 容量。

| 版本 | 耗时(μs) |
|---|---:|
| V27 | 566.778 |
| V28-2warp | 249.822 |
| V28-4warp | 243.974 |
| V29-2warp | 127.035 |
| V29-4warp | 135.214 |

同轮 V27→V28-4warp 加速2.323×，V28-2warp→V29-2warp 加速1.967×，V27→V29-2warp 加速4.461×。该轮日志未注明 GPU。

## 7. 合并加载与资源复用（V30–V32）

V30 将 K/V 相邻两个 B Fragment 的 ldmatrix.x2 合并为 x4，MMA 次数和数据量不变。每 Warp 每 KV Tile 的 ldmatrix 指令数从36降至20（Q 4、K 8、V 8）。

V31 将 `qreg[D/16][4]` 提前加载，整个 KV 循环复用。N=4096、Bc=32 时，每 Warp 的 Q ldmatrix.x4 次数从512降至4；逻辑加载量从256 KiB降至2 KiB。实际寄存器分配需编译器或 NCU 确认。

V32 复用 Q 和 V 双缓冲空间，要求 Br≤2Bc。2 Warp SMEM 从20降至16 KiB，4 Warp 从24降至16 KiB。

```mermaid
flowchart TD
 A[V31: 独立 Q/K/V 空间] --> B[Q 与首块 KV 连续发起异步搬运] --> C[统一等待及 CTA 同步] --> D[Q 加载至 REG] --> E[KV 循环]
 F[V32: Q/V 共享空间] --> G[Q 搬运及等待同步] --> H[Q 加载至 REG] --> I[CTA 同步确保所有 Warp 读完 Q] --> J[首块 KV 搬运及等待同步] --> K[KV 循环]
```

| 版本 | 2 Warp (μs) | 4 Warp (μs) |
|---|---:|---:|
| V29 | 146.242 | 152.181 |
| V30 | 144.494 | 143.511 |
| V31 | **137.708** | **138.006** |
| V32 | 146.389 | 143.554 |

两组柱依次为2 Warp、4 Warp。V31-2warp 本轮达到31.189有效 TFLOPS。V32 相对 V31 耗时增加6.30%和4.02%。全部配置通过日志中的正确性检查。

## 8. 最终主线

**完整技术主线：** V12 → V13 → V19 → V20 → V21 → V22 → V23 → V27 → V28 → V29 → V30 → V31。

**README 精简展示：** V12 → V13 → V19 → V21 → V22 → V27 → V28 → V29 → V31。

V14/V15 为线程分工实验；V16/V17 为资源及累加策略实验；V18 是被继承的有效布局优化；V24/V25 为暂停的TMA分支；V26 待确认；V32为资源复用实验。
