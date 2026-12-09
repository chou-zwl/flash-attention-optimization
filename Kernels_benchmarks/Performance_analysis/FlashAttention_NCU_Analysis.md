# FlashAttention 阶段性 NCU 分析

数据来源：flash_ncu_exported.zip 中16份 Raw CSV；每份一条采样。空白指标表示未采集，不代表零。SMEM 用户占用为静态与动态之和，总占用另含驱动开销。耗时统一为 μs。不同 GPU 不作直接加速比较；组内完整输入参数及重复采样方差尚未核实。

## 1. V1 / V2 / V3 / V4 / V5 — NVIDIA GeForce RTX 3060

| version   |   duration_us |   smem_user_KiB |   smem_total_KiB |   registers | occupancy_pct   |   compute_pct | eligible_warps   | load_conflicts   | store_conflicts   |
|:----------|--------------:|----------------:|-----------------:|------------:|:----------------|--------------:|:-----------------|:-----------------|:------------------|
| V1        |       33072.5 |           1.25  |            2.25  |          47 | —               |        15.408 | —                | —                | —                 |
| V2        |       32888.1 |           0.875 |            1.875 |          44 | 82.237          |        15.449 | 0.065            | —                | —                 |
| V3        |       17901.9 |          33.375 |           34.375 |          40 | 16.642          |        27.755 | 0.115            | —                | —                 |
| V4        |       52390.7 |          65.375 |           66.375 |          44 | 8.332           |        12.227 | 0.041            | —                | —                 |
| V5        |       37357.9 |          64     |           65     |          40 | 8.333           |        16.315 | 0.058            | —                | —                 |

![Duration](figures/ncu_group1.png)

## 2. V6 / V7 — NVIDIA GeForce RTX 3060 Ti

| version   |   duration_us |   smem_user_KiB |   smem_total_KiB |   registers |   occupancy_pct |   compute_pct |   eligible_warps |   load_conflicts |   store_conflicts |
|:----------|--------------:|----------------:|-----------------:|------------:|----------------:|--------------:|-----------------:|-----------------:|------------------:|
| V6        |       8657.02 |          34.375 |           35.375 |          41 |          16.558 |        39.123 |            0.171 |           438064 |       6.2461e+06  |
| V7        |       4557.7  |          35     |           36     |          49 |          16.661 |        61.092 |            0.349 |                0 |       6.20106e+06 |

![Duration](figures/ncu_group2.png)

## 3. V9 / V10 / V11 — NVIDIA GeForce RTX 3060

| version   |   duration_us |   smem_user_KiB |   smem_total_KiB |   registers |   occupancy_pct |   compute_pct |   eligible_warps |   load_conflicts |   store_conflicts |
|:----------|--------------:|----------------:|-----------------:|------------:|----------------:|--------------:|-----------------:|-----------------:|------------------:|
| V9        |       5303.33 |            35   |             36   |          49 |          16.659 |        63.168 |            0.33  |                0 |       5.61801e+06 |
| V10       |       7502.98 |            52   |             53   |          48 |           8.333 |        44.664 |            0.203 |                0 |       0           |
| V11       |       5226.05 |            26.5 |             27.5 |          48 |          24.485 |        72.091 |            0.43  |             2739 |       4.65692e+06 |

![Duration](figures/ncu_group3.png)

## 4. V23 — NVIDIA GeForce RTX 5070

| version   |   duration_us |   smem_user_KiB |   smem_total_KiB |   registers |   occupancy_pct |   compute_pct |   eligible_warps |   load_conflicts |   store_conflicts |
|:----------|--------------:|----------------:|-----------------:|------------:|----------------:|--------------:|-----------------:|-----------------:|------------------:|
| V23       |       756.928 |          42.375 |           43.375 |          56 |          15.942 |        19.841 |            0.142 |      3.25393e+07 |       6.37661e+06 |

## 5. V27 / V28-2W / V28-4W / V29-2W / V29-4W — NVIDIA GeForce RTX 5060 Ti

| version   |   duration_us |   smem_user_KiB |   smem_total_KiB |   registers |   occupancy_pct |   compute_pct |   eligible_warps |   load_conflicts |   store_conflicts |
|:----------|--------------:|----------------:|-----------------:|------------:|----------------:|--------------:|-----------------:|-----------------:|------------------:|
| V27       |       623.296 |          43.375 |           44.375 |          56 |          16.386 |        30.925 |            0.176 |      2.20405e+07 |       3.75186e+06 |
| V28-2W    |       270.72  |          20     |           21     |          71 |          14.906 |        32.919 |            0.147 |      1.83509e+07 |       0           |
| V28-4W    |       265.408 |          24     |           25     |          71 |          15.457 |        33.591 |            0.139 |      1.83501e+07 |       0           |
| V29-2W    |       140.928 |          20     |           21     |          83 |          12.721 |        65.734 |            0.339 |   1057           |       0           |
| V29-4W    |       147.584 |          24     |           25     |          72 |          14.049 |        61.407 |            0.291 |      0           |       0           |

![Duration](figures/ncu_group5.png)

## 6. 优化证据与解释

- V1→V2 归约调整收益有限；V2→V3 耗时下降45.6%，与 KV 复用及线程组织变化一致，不能分离单项贡献。

- V3→V4 双缓冲增加 SMEM，Occupancy 下降，耗时增至2.93倍；资源限制是有数据支持的解释，但非唯一原因。

- V6→V7 Load Bank Conflict 从438064降至0，耗时下降47.4%；Store Conflict 仍存在。

- V9→V10 K 双缓冲增加资源占用，耗时增加41.5%；V11 缩小 Tile 后恢复性能，较 V9 仅快约1.5%，不宜称显著提升。

- V23 单独用于定位 WMMA 中间访存压力；与 V27 不同 GPU，不能直接计算 Padding 收益。

- V27→V28-4W 耗时下降57.4%，普通 shared store wavefronts 降为0；异步搬运仍存在。PTX MMA 与寄存器融合是组合改动。

- V28→V29 同 Warp 配置下，Load Conflict 接近或达到0，Load Wavefronts 下降约87.5%，耗时分别下降48.0%（2W）和44.4%（4W）。Occupancy 并未提高。

![Swizzle](figures/swizzle_wavefronts.png)

HMMA 指标采用指令吞吐率（elapsed），不是理论 FLOPS 利用率。V30–V32 无对应 NCU，不能据此证明其性能变化原因。