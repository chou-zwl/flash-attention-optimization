# Level 3：Qwen2.5-0.5B 模型级NSYS性能分析

## 1. 实验目标与配置

验证V32接入Transformer 后的实际执行路径，分析Prefill、Decode的性能特征，以及算子级优化未明显转化为端到端加速的原因。

测试平台为 RTX 5060 Ti，模型为 Qwen2.5-0.5B（24 层，FP16，B=1，Hq=14，Hkv=2，D=64）。V32 使用 4 Warps，Prefill 采用 V32，Decode 回退 SDPA。测试 N=150、1024、4096，每个场景生成 8 个 Token（一次 Prefill、七次 Decode）。

## 2. 模型执行路径验证

此前统计显示，每个 V32 Custom 场景执行 24 次 V32 Prefill 和 168 次 SDPA Decode，三个场景合计 72 次 V32 和 504 次 SDPA 回退。NSYS 时间线中可见 Decode 阶段的 SDPA Split-KV Kernel，符合后端设计。

## 3. Prefill 性能分析

| N | 后端 | CPU NVTX (ms) | GPU 投影区间 (ms) | Kernel 累计耗时 (ms) |
|---:|---|---:|---:|---:|
|150|SDPA|93.688|93.856|5.852|
|150|V32|67.450|67.863|5.779|
|1024|SDPA|68.394|68.822|23.268|
|1024|V32|66.731|67.157|23.351|
|4096|SDPA|67.184|104.212|100.069|
|4096|V32|67.431|105.154|100.946|

- **短序列（N150）：** V32 的 Kernel 累计耗时仅占 GPU 投影区间的 8.52%，时间线存在大量 Kernel 间隔，表现出明显的 Host-bound 特征。
- **长序列（N4096）：** 上述比例达到 96.00%，GPU Kernel 连续密集，主要表现为 GPU-bound。CPU 提交时间基本不变，但 GPU 计算量显著增加。

### 3.1 CUDA 异步执行与同步等待

N4096 V32 的 CPU Prefill 区间为 67.431 ms，GPU 投影区间为 105.154 ms，相差 37.723 ms。时间线显示 CPU 提前进入 Decode Step 1，随后在 `cudaStreamSynchronize` 处等待约 37 ms，GPU 完成此前的 Prefill 任务后继续执行。

## 4. Attention 优化对模型整体性能的影响

### 4.1 纯 Attention Kernel（24 层累计）

| N | SDPA (ms) | V32 (ms) | SDPA/V32 |
|---:|---:|---:|---:|
|150|0.268|0.187|1.433×|
|1024|1.612|1.694|0.952×|
|4096|17.388|18.238|0.953×|

### 4.2 V32 Prefill 各模块 GPU Kernel 累计耗时（ms）

| 模块 | N150 | N1024 | N4096 |
|---|---:|---:|---:|
|QKV Projection|0.462|2.421|4.581|
|纯 Attention|0.187|1.694|18.238|
|Attention 其他操作|0.524|1.386|4.614|
|Output Projection|0.244|0.959|3.312|
|MLP|3.035|14.450|62.818|
|Normalization|0.596|1.552|5.452|
|LM Head|0.656|0.661|0.662|
|其他|0.075|0.228|1.269|
|合计|5.779|23.351|100.946|

纯 Attention 占比分别为 3.24%、7.25%、18.07%，MLP 在测试范围内始终是主要 GPU 计算模块。随着 N 增加，Attention 的平方复杂度使其占比提高，而 MLP 计算量近似线性增长。

### 4.3 Amdahl 定律

整体理论加速比为 $S=1/[(1-p)+p/s]$，其中 p 为被优化部分原始耗时占比，s 为其加速比。

N150 的 SDPA Attention 占 GPU Kernel 累计耗时约 4.58%，V32 加速比为 1.433×。假设其他模块耗时不变，整体理论加速比仅约 1.014×。因此，短序列算子级优势难以转化为显著模型级加速。

## 5. Decode性能与Split-KV

| N | SDPA Kernel 累计 (ms) | V32 Custom Kernel 累计 (ms) | SDPA GPU 投影 (ms) | V32 GPU 投影 (ms) |
|---:|---:|---:|---:|---:|
|150|29.365|29.355|480.660|444.704|
|1024|29.662|29.678|446.101|448.638|
|4096|30.970|30.990|447.015|450.986|

两种后端的 Decode GPU Kernel 累计耗时基本一致，符合 SDPA 回退设计。整体时间跨度差异主要体现于 Kernel 间隔和任务提交过程。

N4096 的 Decode Step 1、`model.layers.0.self_attn` 时间线明确显示 `flash_fwd_splitkv_kernel` 后执行 `flash_fwd_splitkv_combine_kernel`。Split-KV 沿 KV 序列划分任务，并行计算局部 Attention，再合并局部结果。

若直接沿用 V32 Split-Q 的任务划分，单Token Decode在 B=1、Hq=14、Br=64 时仅有 14 个 CTA，且存在大量无效 Query 行，难以充分利用36个 SM。因此当前 Prefill 使用 V32、Decode 回退 SDPA 的设计合理。

## 6. CUDA API 与小算子开销

此前统计的 CUDA API 累计耗时中，`cudaLaunchKernel` 占 85.7%（46944 次），`cuLaunchKernel` 为 1056 次，合计 48000 次 Launch。

N150 Decode 的 `model.layers.3.input_layernorm` 中可见 8 个短 Kernel，CPU NVTX 为 351.119 μs，GPU 投影为 285.020 μs，存在明显 Kernel 间隔。该现象说明小算子融合和减少 Launch 次数具有潜在价值。

## 7. 总结

- V32已实现Qwen模型Prefill集成，Decode回退路径符合设计。
- 短序列主要表现为Host调度受限，长序列主要表现为GPU计算受限。
- MLP占据主要GPU计算时间，Attention 优化的模型级收益受到Amdahl定律限制。
- Decode阶段观察到SDPA Split-KV与Combine Kernel，验证了长KV序列下的并行执行机制。
