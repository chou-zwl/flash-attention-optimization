本次补充实验是在RTX 5060上完成，特征维度D=64，L2缓存大小为24 MiB，Flush Buffer=256MiB

![Cache Flush 耗时变化](./figures/cache_penalty.png)

灰色区域表示±2%的耗时变化范围。正值表示Cache Flush后耗时增加，负值表示耗时减少。

- 小规模场景的幅值变化在+4.52%～+21.09%；中大规模−1.57%～+1.83%，均位于2%的范围内。

- 小规模Attention对初始L2 Cache状态表现出较明显的敏感性，而中大规模场景的耗时变化均在±2%以内。V32与SDPA未表现出明显不同的缓存依赖性，说明V32的相对性能并不显著依赖跨Kernel的缓存预热。

![V32 与 SDPA 相对性能对比](./figures/speedup_comparison_conti.png)

![V32 与 SDPA 相对性能对比](./figures/speedup_comparison_stride.png)

虚线为SDPA性能基准（1.0×），柱子越长表示V32相对性能越好。

- 在小规模场景下，V32与SDPA对初始缓存状态的敏感程度存在一定差异，尤其是Qwen N150，但Flush前后的性能排名没有改变。
- 在中大规模场景，变化幅度均在2%以内。
- V32相对于SDPA的性能表现并未明显依赖跨Kernel的L2 Cache预热。即使改变初始缓存状态，整体性能对比结论仍然基本一致。