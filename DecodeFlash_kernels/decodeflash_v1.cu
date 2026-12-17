#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>

// 单 Batch、单 Head、单 Warp
// D = 64
// FP16 输入输出，FP32 中间计算
__global__ void decode_fused_v1(
    const half* __restrict__ Q,
    const half* __restrict__ K,
    const half* __restrict__ V,
    half* __restrict__ O,
    int Nkv,
    float scale
) {
    constexpr int D = 64;
    constexpr unsigned MASK = 0xffffffffu;
    int lane = threadIdx.x % 32;
    // 1. Q 常驻 Register
    float q0 = __half2float(Q[lane]);
    float q1 = __half2float(Q[lane + 32]);
    // 2. 初始化 Online Softmax 状态
    float m = -CUDART_INF_F;
    float l = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    // 3. 遍历全部 KV Token
    for (int j = 0; j < Nkv; ++j) {
        // ---------- QK ----------每个线程负责D方向的两个元素的乘加
        float k0 = __half2float(K[j * D + lane]);
        float k1 = __half2float(K[j * D + lane + 32]);
        float score = q0 * k0;
        score = fmaf(q1, k1, score);
        #pragma unroll
        for (int offset = 16;offset > 0;offset /= 2) {
            score += __shfl_xor_sync( MASK, score, offset);
        }
        score *= scale;
        // ---------- Online Softmax ----------新计算出来的score更新历史值
        float m_new = fmaxf(m, score);
        float alpha = expf(m - m_new);
        float beta  = expf(score - m_new);
        l = alpha * l + beta;
        // ---------- PV ---------- 每个线程负责O的两个位置
        float v0 = __half2float(V[j * D + lane]);
        float v1 = __half2float(V[j * D + lane + 32]);
        acc0 = fmaf(beta, v0, alpha * acc0);
        acc1 = fmaf(beta, v1, alpha * acc1);
        m = m_new;
    }
    // 4. 最终归一化
    float inv_l = 1.0f / l;
    O[lane] = __float2half_rn(acc0 * inv_l);
    O[lane + 32] =__float2half_rn(acc1 * inv_l);
}