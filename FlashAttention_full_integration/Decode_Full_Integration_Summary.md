# Decode Attention与完整模型集成性能分析

## 1. Decode Attention：独立Kernel优化与Extension封装

### 1.1 优化机制

Decode阶段Query长度为1，KV Cache长度随上下文增长。与Prefill相比，单Token Attention计算量较低，长上下文下更容易受访存带宽限制。Decode采用独立的V1–V11版本路线，最终V11由`decode_group_v11`和`decode_combine`组成。

| 优化机制 | 作用 |
|---|---|
| Fused Attention / Online Softmax | 融合Attention计算，避免显式写回完整Score矩阵 |
| Split-KV | 将历史KV划分为多个Split，增加并行CTA数量，缓解小Batch下并行度不足 |
| GQA Group KV复用 | 在同一KV Head对应的多个Query Head之间复用KV数据，减少重复访存 |
| Warp级并行及配置调整 | 根据Batch、Head Dimension、KV长度选择Warp数和Split数 |
| Combine Kernel | 合并各Split的局部Softmax统计量与输出，得到最终Attention结果 |

完成PyTorch Extension封装，支持FP16输入输出及符合对齐要求的Stride布局。完整模型接入按Adapter的输入约束选择V11，不满足条件时回退SDPA；本次Qwen模型固定使用D=64、4 Warps、8 Splits。

### 1.2 NCU带宽分析

RTX 5060 Ti，理论显存带宽448 GB/s。下表为主Kernel的NCU实测结果

| 配置 | Warps / Splits | Duration (μs) | 实测DRAM带宽 (GB/s) | 理论峰值比例 | NCU DRAM Throughput | SM Compute Throughput | L2 Hit Rate |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen Long | 8 / 32 | 23.10 | 363.86 | 81.22% | 82.56% | 10.75% | 1.49% |
| Batch32 | 4 / 1 | 167.23 | 412.09 | 91.98% | 93.42% | 8.68% | 0.18% |
| Short D128 | 4 / 8 | 7.49 | 283.38 | 63.25% | 64.60% | 10.47% | 5.04% |
| Max Speedup | 1 / 1 | 167.87 | 100.09 | 22.34% | 22.70% | 1.68% | 0.82% |

- Qwen长上下文与Batch32配置中，DRAM吞吐率高、SM计算吞吐率低、L2命中率低，支持主Kernel呈现明显的Memory-bound特征；Batch32已接近显存带宽上限。
- 主Kernel带宽并非完整算子带宽。按两个Kernel实际DRAM流量之和除以累计执行时间计算，Qwen Long和Batch32的综合带宽分别约为302.83和405.36 GB/s，对应理论峰值的67.60%和90.48%。

## 2. 完整模型集成：Prefill V32 + Decode V11

### 2.1 接入方式与执行路径

RTX 5060 Ti，Qwen2.5-0.5B，Transformers 4.57.1，FP16，B=1，24层，Hq=14，Hkv=2，D=64。采用无Padding的Dynamic Cache推理，不修改模型权重，未使用CUDA Graph或Static Cache。通过AttentionInterface注册自定义Backend，根据Q/KV长度、Mask、Stride及数据类型选择算子，不符合条件时回退SDPA。

| 模式 | Prefill | Decode | 每次生成32 Token的V32 / V11 / Adapter SDPA调用次数 |
|---|---|---|---|
| baseline | SDPA | SDPA | 原生Backend，不经过自定义Adapter |
| prefill_only | V32 | SDPA | 24 / 0 / 744 |
| decode_only | SDPA | V11 | 0 / 744 / 24 |
| full_custom | V32 | V11 | 24 / 744 / 0 |

V32采用4 Warps，V11采用4 Warps、8 Splits。7种Benchmark输入长度下，full_custom均完成24次Prefill及744次Decode自研算子调用，无SDPA回退。

### 2.2 模型Benchmark

RTX 5060 Ti，生成32 Token，N=37/128/256/513/1024/2048/4096。TTFT包含Prefill及首Token选择，TPOT为后续31 Token的平均延迟。基线使用Transformers原生SDPA Backend。下表列出全部长度的baseline与full_custom结果。

| N | SDPA TTFT (ms) | Full TTFT (ms) | SDPA TPOT (ms/token) | Full TPOT (ms/token) | SDPA / Full (tokens/s) | 峰值显存 (MiB) |
|---:|---:|---:|---:|---:|---|---:|
|37|20.193|20.108|18.600|18.753|53.620 / 53.209|961.032|
|128|20.238|20.484|18.846|19.091|52.911 / 52.264|966.263|
|256|20.951|20.662|19.223|19.095|51.869 / 52.235|974.235|
|513|20.557|20.293|19.111|18.897|52.203 / 52.797|983.240|
|1024|24.676|24.695|18.940|18.772|52.305 / 52.750|1008.065|
|2048|47.687|47.910|18.938|18.851|50.416 / 50.613|1057.838|
|4096|103.627|104.392|18.934|18.907|46.338 / 46.343|1150.385|

四种模式的完整结果见附录。完整自研路径与基线的TTFT、TPOT、生成吞吐量整体接近，峰值显存相同，未观察到显著端到端加速。

### 2.3 NSYS模型内Attention性能

RTX 5060 Ti，N=150/1024/4096，四种模式，每次生成8 Token（1次Prefill、7次Decode）。通过CUDA API correlationId与NVTX关联Kernel，12个场景、96,336个Kernel全部成功关联。以下比较同一采集环境下的Attention Core累计GPU Kernel时间，包含全部24层；Decode按每Token平均，V11包含主Kernel及Combine。

| N | SDPA Prefill (ms) | V32 Prefill (ms) | Prefill加速比 | SDPA Decode (μs/token) | V11 Decode (μs/token) | Decode加速比 |
|---:|---:|---:|---:|---:|---:|---:|
|150|0.276|0.175|1.58×|211.40|76.52|2.76×|
|1024|1.599|1.612|0.99×|198.66|103.07|1.93×|
|4096|17.322|18.349|0.94×|239.46|178.06|1.34×|

V32在短序列中具有优势，长序列与SDPA接近或略慢；V11在三种序列长度下均获得模型内Attention核心计算加速（1.34–2.76×），每Token累计节省约0.061–0.135 ms。

### 2.4端到端性能瓶颈分析

以Baseline为例，模块占比的分母为GPU Kernel累计执行时间；GPU活动占比为已关联Kernel、Memcpy、Memset时间区间的并集除以阶段时间跨度。

| N | Prefill MLP占比 | Prefill Attention占比 | Prefill GPU活动占比 | Decode MLP占比 | Decode Attention占比 | Decode GPU活动占比 |
|---:|---:|---:|---:|---:|---:|---:|
|150|52.28%|4.82%|15.72%|47.92%|5.24%|13.02%|
|1024|63.07%|6.79%|69.59%|47.55%|4.88%|12.66%|
|4096|63.60%|16.83%|98.79%|45.53%|5.63%|10.11%|

- 长序列Prefill：N=4096时MLP占GPU Kernel累计时间63.60%，Attention占16.83%，GPU活动占比98.79%，主要GPU计算负载来自MLP等线性层。
- Decode：MLP约占GPU Kernel累计时间45.5%–47.9%，Attention仅约4.9%–5.6%；每Token约984–1008次Kernel Launch，Launch API累计约7.31–7.53 ms。NSYS采集阶段GPU活动占比约10%–13%，存在大量执行间隙。
- V11减少的Attention核心执行时间相对于约19 ms的正常Benchmark TPOT较小，因此收益未充分转化为端到端加速。
- NSYS插桩会影响时间；阶段跨度包含CPU NVTX范围并延伸至关联GPU活动结束，不能直接视为正常Benchmark TPOT。GPU活动间隙不等于纯CPU开销，CPU调度、Launch及同步是重要瓶颈嫌疑，尚未通过控制变量实验分离各自贡献。模块归属基于Host Launch和NVTX，KV Cache Concat根据Kernel名称推断，部分RoPE操作可能归入其他Attention操作。

## 附录：四种模型运行模式完整Benchmark

| N | 模式 | TTFT (ms) | TPOT (ms/token) | tokens/s | V32 / V11 / Adapter SDPA |
|---:|---|---:|---:|---:|---|
|37|baseline|20.193|18.600|53.620|0 / 0 / 0|
|37|prefill_only|20.141|18.854|52.928|24 / 0 / 744|
|37|decode_only|20.491|18.570|53.678|0 / 744 / 24|
|37|full_custom|20.108|18.753|53.209|24 / 744 / 0|
|128|baseline|20.238|18.846|52.911|0 / 0 / 0|
|128|prefill_only|20.462|19.210|51.964|24 / 0 / 744|
|128|decode_only|21.300|18.980|52.526|0 / 744 / 24|
|128|full_custom|20.484|19.091|52.264|24 / 744 / 0|
|256|baseline|20.951|19.223|51.869|0 / 0 / 0|
|256|prefill_only|20.592|19.698|50.678|24 / 0 / 744|
|256|decode_only|22.269|20.087|49.621|0 / 744 / 24|
|256|full_custom|20.662|19.095|52.235|24 / 744 / 0|
|513|baseline|20.557|19.111|52.203|0 / 0 / 0|
|513|prefill_only|20.675|19.457|51.317|24 / 0 / 744|
|513|decode_only|21.018|18.982|52.510|0 / 744 / 24|
|513|full_custom|20.293|18.897|52.797|24 / 744 / 0|
|1024|baseline|24.676|18.940|52.305|0 / 0 / 0|
|1024|prefill_only|24.689|19.247|51.501|24 / 0 / 744|
|1024|decode_only|24.696|18.624|53.152|0 / 744 / 24|
|1024|full_custom|24.695|18.772|52.750|24 / 744 / 0|
|2048|baseline|47.687|18.938|50.416|0 / 0 / 0|
|2048|prefill_only|47.850|19.304|49.516|24 / 0 / 744|
|2048|decode_only|47.777|18.682|51.051|0 / 744 / 24|
|2048|full_custom|47.910|18.851|50.613|24 / 744 / 0|
|4096|baseline|103.627|18.934|46.338|0 / 0 / 0|
|4096|prefill_only|104.372|19.299|45.544|24 / 0 / 744|
|4096|decode_only|103.675|18.741|46.736|0 / 744 / 24|
|4096|full_custom|104.392|18.907|46.343|24 / 744 / 0|

