# Level 3：FlashAttention V32 真实模型集成与性能总结

## 1. 实验说明

通过Transformers AttentionInterface将V32接入Qwen2.5-0.5B，不修改模型权重。符合条件的等长、无 Padding、Causal Prefill使用 V32，Decode及不支持的输入回退 SDPA。仅比较本阶段两个 Backend。实验在NVIDIA GeForce RTX 5060上完成。测试规格：Hq=14，Hkv=2，D=64，GQA group=7，Batch / Warp=1 /4W,序列长度N=37、128、256、513、1024、2048、4096；生成32Token。

基线为Transformers SDPA Backend，性能测试使用随机无Padding Token，双方使用相同模型实例和输入。TTFT为Prefill并选出第一个Token的时间，不含模型加载和分词；Decode为后续31次缓存解码的平均每Token耗时。TTFT和Decode分别取5次中位数；吞吐率以每次总时间的中位数计算，显存取5次峰值中的最大值。

## 2. 代表性性能表格

选取5组短、中、长序列；完整14组数据保存在 `raw/benchmark_model.csv`。

### 2.1 延迟

| N | SDPA TTFT (ms) | V32 TTFT (ms) | SDPA Decode (ms/token) | V32 Decode (ms/token) | TTFT 加速比 |
|---:|---:|---:|---:|---:|---:|
| 37 | 32.699 | 32.425 | 29.780 | 30.328 | 1.0085× |
| 256 | 32.473 | 32.191 | 30.194 | 31.023 | 1.0088× |
| 1024 | 32.956 | 32.766 | 30.152 | 30.534 | 1.0058× |
| 2048 | 56.056 | 56.371 | 30.200 | 30.683 | 0.9944× |
| 4096 | 121.007 | 122.062 | 30.237 | 30.561 | 0.9914× |

### 2.2 生成吞吐率与显存

| N | SDPA (tokens/s) | V32 (tokens/s) | SDPA (MiB) | V32 (MiB) |
|---:|---:|---:|---:|---:|
| 37 | 33.384 | 32.845 | 961.032 | 961.032 |
| 256 | 33.044 | 32.189 | 974.235 | 974.235 |
| 1024 | 33.069 | 32.676 | 1008.065 | 1008.065 |
| 2048 | 32.250 | 31.758 | 1057.838 | 1057.838 |
| 4096 | 30.233 | 29.923 | 1150.385 | 1150.385 |

## 3. 性能曲线

曲线使用全部7种序列长度。模型级测试不使用 Attention 有效 TFLOPS。

### TTFT

![TTFT](figures/ttft.png)

### Decode 延迟

![Decode 延迟](figures/decode.png)

### 生成吞吐率

![生成吞吐率](figures/throughput.png)

### 峰值已分配显存

![峰值已分配显存](figures/memory.png)

## 4. 性能与集成总结

- **Prefill：** 7种长度的TTFT差异均小于1%；N≤1024 时 V32 略快，N=2048、4096 时略慢，整体基本持平。Attention仅是模型的一部分，QKV Projection、RoPE、MLP 等未被优化。
- **Decode：** V32 Backend延迟增加约0.84%～2.74%。Decode 实际使用SDPA，额外分发判断与计数会引入额外开销。
- **吞吐率：** 整体下降约0.76%～2.59%，未实现模型级生成加速。32 Token生成中有31次 Decode，当前v32优化范围仅为Prefill。
- **显存：** 两种Backend在全部长度下峰值已分配显存一致。
- **集成验证：** 5组接口测试通过；5组模型 Logits 检查通过，最大 Relative L2 为0.2877%，最低 Top-1 一致率98.46%；单个 Prompt 的16 Token 贪心生成结果一致。每次 Prefill 的24层均实际调用 V32。每组正式性能测试记录120次 V32、3720次 SDPA Fallback，符合5次重复的预期。

## 5. 框架接入问题、排查与解决

### 5.1 数值完全一致但实际全部回退

`model_correctness_v2.log` 显示 N=17 时误差为0，但 `calls={'sdpa': 24}`，触发 `Prefill did not use V32 in every layer`。这表明单纯比较输出无法验证自定义算子是否真正执行。

通过 `model_debug.log` 检查 dtype、shape、stride、对齐、causal、scaling、dropout 等条件：Q stride=(15232,64,896,1)，K/V stride=(2176,64,128,1)，均满足输入要求；真正阻塞的是 `mask is not None`。实际 Mask 为 [1,1,17,17] Boolean Tensor，采样区域为下三角。

继续检查 `mask_debug.log`：原始 `attention_mask=None`，`mask_function=and_mask`，`allow_is_causal_skip=False`，最终未返回 None。可能涉及附加 Mask 组合逻辑，但日志不足以确认具体触发条件。

### 5.2 修复与验证

在无 Padding 的模型测试中显式传入全1二维 Mask：

```python
out = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
```

性能测试Prefill使用 `use_cache=True, logits_to_keep=1`；Decode随缓存增长构造对应长度的全1 Mask。此方案在本次输入条件下使框架省略显式四维 Causal Mask，由V32内部处理因果约束。

保留 `supported()` 对显式Mask的限制，保留原始Mask、scaling等参数的SDPA回退，不强制清除复杂Mask。`model_correctness_v3.log` 确认全部5种长度均有24次V32调用，生成测试记录24次V32和360次SDPA，最终性能测试调用次数断言全部通过。

## 6. 结论

完成自定义CUDA Attention 算子从PyTorch Extension 到真实Qwen模型的接入、执行路径验证及模型级性能评估。Prefill TTFT与SDPA基本持平，峰值已分配显存一致，但整体生成吞吐率未提升，主要原因在于V32仅优化Prefill阶段的Attention核心计算，其算子级性能收益受到模型其他计算模块的稀释，未能形成显著的 TTFT优势。同时，本次自回归生成任务的执行时间主要集中于Decode阶段，而V32尚不支持Decode，需要通过自定义Backend回退至SDPA。额外的条件判断、函数分发及调用统计可能引入一定的调度开销，使Decode延迟略有增加。当前仅支持符合约束的等长Causal Prefill，Decode、Padding等场景仍回退SDPA。

详细性能分析报告：[Level3_nsys_analysis.md](./Level3_nsys_analysis.md)

