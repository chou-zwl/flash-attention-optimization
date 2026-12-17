#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>
//多个Warp完成,但还是启动一个CTA，只是增加CTA内部的并行度
template<int D, int WARPS>
__global__ void decode_fused_v2(
    const half* __restrict__ Q,
    const half* __restrict__ K,
    const half* __restrict__ V,
    half* __restrict__ O,
    int Nkv,
    float scale
) {
    static_assert(D % 32 == 0);
    constexpr int ITEMS = D / 32;
    constexpr unsigned MASK = 0xffffffffu;
    int warp_id = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    __shared__ float partial_m[WARPS];
    __shared__ float partial_l[WARPS];
    __shared__ float partial_a[WARPS][D];
    // 1. 初始化 Register
    float q[ITEMS];
    float acc[ITEMS];
    #pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        q[i] = __half2float(Q[lane + i * 32]);
        acc[i] = 0.0f;
    }
    float m = -CUDART_INF_F;
    float l = 0.0f;
    // 2. 不同 Warp 独立遍历 KV
    for (int j = warp_id; j < Nkv; j += WARPS) {
        // ---------- QK ----------
        float score = 0.0f;
        #pragma unroll
        for (int i = 0; i < ITEMS; ++i) {
            int d = lane + i * 32;
            float k = __half2float(K[j * D + d]);
            score = fmaf(q[i], k, score);
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset /= 2) {
            score += __shfl_xor_sync(
                MASK, score, offset
            );
        }
        score *= scale;
        // ---------- Online Softmax ----------//warp更新自己负责的score
        float m_new = fmaxf(m, score);
        float alpha = expf(m - m_new);
        float beta = expf(score - m_new);
        l = alpha * l + beta;
        // ---------- PV ----------
        #pragma unroll
        for (int i = 0; i < ITEMS; ++i) {
            int d = lane + i * 32;
            float v = __half2float(V[j * D + d]);
            acc[i] = fmaf(beta, v, alpha * acc[i]);
        }
        m = m_new;
    }
    // 3. 保存各 Warp 的局部状态
    if (lane == 0) {
        partial_m[warp_id] = m;
        partial_l[warp_id] = l;
    }
    #pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        partial_a[warp_id][lane + i * 32] = acc[i];
    }
    __syncthreads();
    // 4. Warp 0合并全部局部状态
    if (warp_id == 0) {
        // 4.1 全局最大值
        float global_m = -CUDART_INF_F;
        #pragma unroll
        for (int w = 0; w < WARPS; ++w) {
            global_m = fmaxf(global_m, partial_m[w]);
        }
        // 4.2 初始化全局状态
        float global_l = 0.0f;
        float global_a[ITEMS];
        #pragma unroll
        for (int i = 0; i < ITEMS; ++i) {
            global_a[i] = 0.0f;
        }
        // 4.3 统一尺度并合并
        #pragma unroll
        for (int w = 0; w < WARPS; ++w) {
            float alpha = 0.0f;
            if (partial_l[w] > 0.0f) {
                alpha = expf(partial_m[w] - global_m);
            }
            global_l += alpha * partial_l[w];
            #pragma unroll
            for (int i = 0; i < ITEMS; ++i) {
                int d = lane + i * 32;
                global_a[i] = fmaf(alpha,partial_a[w][d],global_a[i]);
            }
        }
        // 5. 最终归一化
        float inv_l = global_l > 0.0f? 1.0f / global_l: 0.0f;
        #pragma unroll
        for (int i = 0; i < ITEMS; ++i) {
            O[lane + i * 32] =__float2half_rn(global_a[i] * inv_l);
        }
    }
}