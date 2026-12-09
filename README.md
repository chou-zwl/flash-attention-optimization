## 1. 项目概述

本项目从CUDA C++实现FlashAttention前向算子出发，经过V1–V32的迭代优化，逐步完成PyTorch Extension封装、Transformer功能适配以及Qwen2.5-0.5B真实模型集成，形成从独立Kernel到模型推理的完整验证流程。

| 阶段 | 主要工作 | 主要结果 |
|---|---|---|
| 独立Kernel | CUDA Core → WMMA → PTX MMA，寄存器融合、异步搬运、Swizzle | 相对CUDA core的基线版本最高加速 29.38×，峰值38.15TFLOPS |
| Level 1 | PyTorch Extension、FP16 输入输出 | 连续输入8/15组领先SDPA，峰值38.82TFLOPS |
| Level 2 | 原生 GQA、Stride、Causal、尾块处理 | 连续输入18/26组领先，Causal长序列延迟降低约47% |
| Level 3 | Qwen模型接入、Prefill加速与Decode回退 | 24 层Prefill均调用V32，TTFT与SDPA差异小于1% |

最终Benchmark均在RTX 5060上完成。早期Kernel NCU使用多种GPU，仅在同组实验内比较。下文加速比统一为基线延迟 / 自研延迟；TFLOPS为有效计算吞吐率，并非硬件计数器测量值。

## 2. 独立CUDA Kernel优化与性能

### 2.1 优化路线

| 版本 | 代表性优化 |
|---|---|
| V1–V11 | CUDA Core 实现 Online Softmax、KV 复用、Warp 级归约与计算、ILP 和 Tile 调整 |
| V12–V19 | WMMA Tensor Core 计算、并行 Softmax、K 布局调整 |
| V20–V27 | FP16 输入、cp.async 异步搬运、KV 双缓冲、Shared Memory Padding |
| V28–V29 | PTX MMA、ldmatrix、寄存器级融合、XOR Swizzle |
| V30–V32 | ldmatrix.x4、Q 寄存器常驻、Q/V Shared Memory 复用 |

### 2.2 最终Benchmark

B=4，H=8，N=M，非因果；D=32/64/128，N=256/512/1024/2048/4096。下表选取代表性形状，以及各阶段的代表版本，单位 ms；V31/V32 各取最快 Warp 配置。

| D | N | V11 | V19 | V27 | V31 | V32 | cuBLAS FP16 | cuBLAS FP32 | SDPA Flash |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|32|256|0.16046|0.06677|0.03998|0.01158|0.01214|0.11785|0.16095|0.01730|
|64|1024|5.11726|2.12607|1.36780|0.24690|0.24518|1.05923|1.81683|0.23387|
|64|4096|80.5078|31.4296|21.0976|3.71533|3.63673|16.1486|28.5987|3.55494|
|128|4096|211.721|75.5912|46.8702|7.38978|7.20586|19.1845|52.5126|7.58344|

- 自研最优版本相对V11最高加速29.38×，相对cuBLAS FP16最高10.18×。
- 相对SDPA Flash的性能达成率为93.49%–149.37%，15 种形状中领先 9 种；D=128 全部领先。
- 峰值有效吞吐率38.15 TFLOPS（V32，D=128，N=4096）。

此阶段完成高性能独立Attention Kernel，实现与SDPA Flash具有竞争力的性能。此阶段V11为FP32，V19为FP32输入内部转 half，后续Tensor Core版本为 FP16 输入、FP32 输出，SDPA 为FP16输出。

具体性能分析见：[FlashAttention Kernel 性能总结](./Kernels_benchmarks/Performance_analysis/kernels_summary.md)

## 3. Level 1：PyTorch Extension与FP16输出适配

完成 C++/CUDA Extension 封装，支持 JIT/AOT 构建；本节最终 FP16输出实验采用 JIT。输入输出均为FP16，保留FP32 MMA累加及Online Softmax。

B=4，H=8，非因果 MHA。V32 Python 取连续输入最快 Warp 配置；NC 表示非连续输入，包含QKV布局转换。延迟单位 ms。

| D | N | SDPA | V32 Python | Warp | 加速比 | V32 / SDPA TFLOPS | V32 NC 最优 | SDPA NC |
|---:|---:|---:|---:|---|---:|---|---:|---:|
|32|256|0.031140|0.013667|2W|2.278×|19.64 / 8.62|0.056869|0.031415|
|64|256|0.049687|0.024854|2W|1.999×|21.60 / 10.81|0.091724|0.049681|
|64|4096|3.487406|3.578603|4W|0.975×|38.41 / 39.41|3.901974|3.488319|
|128|4096|7.481973|7.081464|4W|1.057×|38.82 / 36.74|7.709474|7.486891|

完成独立Kernel到PyTorch算子的封装及FP16输出适配，连续输入保持竞争力；且连续Python封装未表现出明显性能损失，但非连续输入全部落后 SDPA，布局转换成为实际应用的主要短板，推动Level 2原生Stride改造。

具体分析见：[Level1 性能总结](./FlashAttention_extension/Level1_Report/Level1_Summary.md)

## 4. Level 2：Transformer功能适配

支持原生 GQA/MQA、Stride 寻址、BNHD 输出、Causal Mask、Causal Tile Skipping 和任意正整数等长 Q/KV 序列。SDPA 强制 FlashAttention，GQA 使用 enable_gqa，输出转为连续 BNHD。

Shape 为 [B,Hq,Hkv,N,D]，延迟单位 ms；连续及 Strided 均取最快 V32 Warp 配置。

| 场景 | Shape | V32 连续 | SDPA 连续 | V32 Strided | SDPA Strided | Strided 加速比 |
|---|---|---:|---:|---:|---:|---:|
| MHA | [4,8,8,4096,64] |3.691497|3.572217|3.691201|3.469843|0.940×|
| GQA | [4,8,2,256,32] |0.014533|0.065845|0.014524|0.039978|2.753×|
| GQA | [4,8,2,4096,64] |3.691110|3.588289|3.691577|3.487990|0.945×|
| Causal GQA | [4,8,2,4096,64] |1.945452|1.947541|1.945421|1.845737|0.949×|
| Causal GQA | [4,8,2,4096,128] |3.938512|4.098907|3.940313|3.885795|0.986×|
| Qwen Prefill | [1,14,2,150,64] |0.010850|0.070093|0.010916|0.042967|3.936×|
| Qwen Prefill | [1,14,2,4096,64] |—|—|0.902068|0.858659|0.952×|

### Causal Tile Skipping

B=4，Hq=8，Hkv=2，N=4096，4 Warps，连续输入。

| D | Non-causal (ms) | Causal (ms) | 延迟降幅 |
|---:|---:|---:|---:|
|32|2.005299|1.066215|46.83%|
|64|3.691110|1.945452|47.29%|
|128|7.517209|3.938512|47.61%|

此阶段V32 已具备Transformer Prefill所需的主要计算与布局能力，消除Level 1的输入转换短板。短序列具有明显算子级优势，长序列性能接近SDPA；不支持的显式Mask、非等长 Q/KV 及 Decode 仍需回退。
具体分析见：[Level2 性能总结](./FlashAttention_transformer/Level2_Report/Level2_Summary.md)

## 5. Level 3：Qwen2.5-0.5B真实模型集成

通过 Transformers AttentionInterface 注册自定义 Backend，不修改模型权重。B=1，24 层，Hq=14，Hkv=2，D=64，4W；符合条件的Causal Prefill使用 V32，Decode及不支持的输入回退 SDPA。

RTX 5060，生成32 Token，7种输入长度。TTFT包含Prefill 和首Token 选择；Decode 为后续31 Token的平均每Token延迟。基线为Transformers SDPA Backend，而非强制FlashAttention。

| N | SDPA TTFT (ms) | V32 TTFT (ms) | SDPA Decode (ms/token) | V32 Decode (ms/token) | SDPA / V32 (tokens/s) | 两者峰值显存 (MiB) |
|---:|---:|---:|---:|---:|---|---:|
|37|32.699|32.425|29.780|30.328|33.384 / 32.845|961.032|
|1024|32.956|32.766|30.152|30.534|33.069 / 32.676|1008.065|
|2048|56.056|56.371|30.200|30.683|32.250 / 31.758|1057.838|
|4096|121.007|122.062|30.237|30.561|30.233 / 29.923|1150.385|

短序列表现为Host-bound，长序列表现为GPU-bound。本阶段完成真实模型接入、正确性及执行路径验证。V32的优化范围仅为Prefill 核心Attention，收益受其他模型模块和Decode阶段限制，因此没有表现出模型级的加速。
具体分析见：[Level3 性能总结](./FlashAttention_transformers_integration/Level3_Report/Level3_Summary.md)

## 6. 结论

1. **Kernel 层：** 完成32个版本的迭代，最终自研版本达到与SDPA Flash基本持平的吞吐性能。
2. **框架层：** 完成PyTorch Extension封装和FP16输出适配，连续输入峰值达到38.82 TFLOPS。
3. **算子适配层：** 实现原生GQA、Stride、Causal和尾块支持，消除输入布局复制，长序列Causal Tile Skipping降低约47% 延迟。
4. **模型层：** 成功接入Qwen2.5-0.5B，24 层Prefill均使用V32，TTFT与SDPA基本持平，但未实现端到端生成加速，因为Attention耗时占比有限，且优化范围仅限于prefill阶段，而decode阶段占据绝大部分推理时间，再加上自定义后端会引入额外的开销，可能抵消kernel带来的性能优势。

总结：项目完成了从CUDA Kernel优化、框架封装、Transformer适配到真实模型集成的完整流程，并通过Benchmark、NCU 和 NSYS验证各阶段成果。当前实现定位为特定约束下的FP16前向Prefill算子，而非通用Attention或完整推理引擎。

