# FlashAttention CUDA Core 优化历程（V1–V11）

## 1. 项目概述

本阶段使用 CUDA Core 实现 FlashAttention，采用 FP32 输入、计算和输出，通过 Online Softmax、分块计算及延迟归一化避免在全局内存中存储完整注意力矩阵。在此基础上逐步优化数据复用、Shared Memory 布局、Warp 任务划分、指令级并行和异步流水线。

## 2. 版本演进路线

```mermaid
flowchart TD
    V1[ V1 基础实现 ] --> V2[V2 两级 Warp Reduce]
    V2 --> V3[V3 KV 复用与 cp.async]
    V3 --> V4[V4 KV 双缓冲]
    V4 --> V5[V5 Warp 分工与 Q/P 寄存器化]
    V3 --> V6[V6 K Padding]
    V6 --> V7[V7 Warp-per-Query]
    V5 -. 思路复用 .-> V7
    V7 --> V8[V8 P 寄存器化]
    V7 --> V9[V9 PV 四路 ILP]
    V9 --> V10[V10 K-only 双缓冲]
    V10 --> V11[V11 Bc 参数调优]
    classDef main fill:#e4f3e8,stroke:#32834c,color:#173d25;
    class V1,V3,V6,V7,V9,V11 main;
```

**主线展示版本：V1 → V3 → V6 → V7 → V9 → V11。**

主线是性能与技术里程碑的筛选，并非严格的源码继承链。V2、V10的改动分别被 V3、V11继承。

## 3. 各版本优化内容

| 版本 | 基础版本 | 优化内容 | 实验结论 |
|---|---|---|---|
| **V1** | — | CTA-per-Query，Online Softmax，算子融合及延迟归一化 | 初始基线 |
| V2 | V1 | 两级 Warp Reduce，减少共享内存归约开销 | 无明显收益 |
| **V3** | V2 | 每 CTA 处理4个 Query，KV Tile 共享复用，cp.async 单缓冲 | 明显提升 |
| V4 | V3 | K/V 异步双缓冲，预取下一 Tile | 性能下降 |
| V5 | V4 | Warp-per-Query，Q/P 寄存器化及 Shuffle 广播 | 优于 V4，但未超过 V3 |
| **V6** | V3 | K Stride 从64增至68，缓解 Bank Conflict | 明显提升 |
| **V7** | V6 | 每 Warp 独立处理一个 Query，消除跨 Warp 归约 | 明显提升 |
| V8 | V7 | P 寄存器化，Shuffle 替代 SMEM 广播，并调整循环展开 | 无明显收益 |
| **V9** | V7 | PV 四路独立累加，提高 ILP | 明显提升 |
| V10 | V9 | K 双缓冲、V 单缓冲 | 性能下降 |
| **V11** | V10 | Bc 从64减至32，调整线程分工及缓冲区 | 第三阶段最优自定义版本 |

## 4. 主线优化机制

### V1：基础 FlashAttention

```mermaid
flowchart LR
    A[QK 点积] --> B[Online Softmax] --> C[PV 与历史 O 更新] --> D[最终归一化]
    C -. 下一 KV Tile .-> A
```

每 CTA 处理一行 Q，遍历 KV Tile；不生成完整的 GMEM Score/P 矩阵。主要不足是 K 非合并访存、KV 缺少跨 Query 复用以及 CTA 归约开销。

### V3：KV 数据复用与异步搬运

```mermaid
flowchart TD
    G[GMEM K/V] -->|cp.async 16B| S[SMEM KV Tile]
    S --> Q0[Query 0]
    S --> Q1[Query 1]
    S --> Q2[Query 2]
    S --> Q3[Query 3]
```

同一 CTA 内4个 Query 串行复用 KV Tile。Bc 从128调整为64，K/V 协作加载至 SMEM。cp.async 后立即等待，尚未形成跨 Tile 流水线。

### V6：K Padding

```text
Stride = 64: Lane  0  1  2  3  4  5  6  7 ...
             Bank  0  0  0  0  0  0  0  0 ...

Stride = 68: Lane  0  1  2  3  4  5  6  7 ...
             Bank  0  4  8 12 16 20 24 28 ...
```

针对不同行、相同列的 FP32 标量访问，理论冲突由32-way降至4-way，同时保持16B异步搬运对齐。K 缓冲区仅增加1 KiB。

### V7：Warp-per-Query

```mermaid
flowchart TD
    KV[共享 KV Tile] --> W0[Warp 0 / Q0]
    KV --> W1[Warp 1 / Q1]
    KV --> W2[Warp 2 / Q2]
    KV --> W3[Warp 3 / Q3]
```

将4个 Query 的串行计算改为4个 Warp 独立并行计算。Softmax 使用 Warp Reduce，每个 Warp 独立维护 m、l 和 O，减少 CTA 同步。

### V9：PV 指令级并行（ILP）

```text
V7: acc ── FMA0 ── FMA1 ── FMA2 ── FMA3

V9: acc0 ── FMA0 ── ... ──┐
    acc1 ── FMA1 ── ... ──┤
    acc2 ── FMA2 ── ... ──┼── 合并部分和
    acc3 ── FMA3 ── ... ──┘
```

每个输出维度使用4条独立累加链，减少连续 FMA 的数据依赖，为指令调度提供更多并行机会。

### V11：流水线与 Tile 参数调优

| 参数 | V10 | V11 |
|---|---:|---:|
| Bc | 64 | 32 |
| Warp/CTA | 4 | 4 |
| KV 循环次数（N=4096） | 64 | 128 |
| Shared Memory/CTA | 52 KiB | 26.5 KiB |

保留K-only 双缓冲与 PV 四路 ILP，通过减小 Bc 降低 Shared Memory资源压力。

- 主线：V1（基础融合）→ V3（数据复用）→ V6（Bank Conflict）→ V7（Warp 分工）→ V9（ILP）→ V11（流水线与参数调优）。
- V4、V10 表明双缓冲并不必然提高性能；额外资源占用可能抵消流水线收益。
- V8表明寄存器化并不必然优于Shared Memory Broadcast。
- V11定为CUDA Core阶段最终版本。
