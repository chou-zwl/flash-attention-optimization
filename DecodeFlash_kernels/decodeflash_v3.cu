#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <stddef.h>

template<int D, int WARPS>
__global__ void decode_fused_v3(
    const half* __restrict__ Q,
    const half* __restrict__ K,
    const half* __restrict__ V,
    half* __restrict__ O,
    int Hq,
    int Hkv,
    int Nkv,
    float scale
) {
    static_assert(D == 32 || D == 64 || D == 128);
    static_assert(WARPS > 0 && WARPS <= 32);
    constexpr int ITEMS = D / 32;
    constexpr unsigned MASK = 0xffffffffu;
    // 1. Grid 任务划分
    int batch  = blockIdx.y;
    int q_head = blockIdx.x;
    int warp_id = threadIdx.x / 32;
    int lane    = threadIdx.x % 32;
    // 2. GQA Head 映射
    int group_size = Hq / Hkv;
    int kv_head = q_head / group_size;
    // 3. Q/O 地址偏移
    size_t q_offset =((size_t)batch * Hq + q_head) * D;
    Q += q_offset;
    O += q_offset;
    // 4. K/V 地址偏移
    size_t kv_offset =((size_t)batch * Hkv + kv_head)* Nkv * D;
    K += kv_offset;
    V += kv_offset;
    // 5. Shared Memory
    __shared__ float partial_m[WARPS];
    __shared__ float partial_l[WARPS];
    __shared__ float partial_a[WARPS][D];
    // 6. Q 常驻 Register
    float q[ITEMS];
    float acc[ITEMS];
    #pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        q[i] = __half2float(Q[lane + i * 32]);
        acc[i] = 0.0f;
    }
    float m = -CUDART_INF_F;
    float l = 0.0f;
    // 7. 各 Warp 独立遍历 KV
    for (int j = warp_id; j < Nkv; j += WARPS) {
        size_t row_offset = (size_t)j * D;
        // ---------- QK ----------
        float score = 0.0f;
        #pragma unroll
        for (int i = 0; i < ITEMS; ++i) {
            int d = lane + i * 32;
            float k = __half2float(K[row_offset + d]);
            score = fmaf(q[i], k, score);
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset /= 2) {
            score += __shfl_xor_sync(MASK, score, offset);
        }
        score *= scale;
        // ---------- Online Softmax ----------
        float m_new = fmaxf(m, score);
        float alpha = expf(m - m_new);
        float beta  = expf(score - m_new);
        l = alpha * l + beta;
        // ---------- PV ----------
        #pragma unroll
        for (int i = 0; i < ITEMS; ++i) {
            int d = lane + i * 32;
            float v = __half2float(V[row_offset + d]);
            acc[i] = fmaf(beta, v, alpha * acc[i]);
        }
        m = m_new;
    }
    // 8. 保存局部状态
    if (lane == 0) {
        partial_m[warp_id] = m;
        partial_l[warp_id] = l;
    }
    #pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        partial_a[warp_id][lane + i * 32]
            = acc[i];
    }
    __syncthreads();
    // 9. Warp 0 合并所有局部状态
    if (warp_id == 0) {
        float global_m = -CUDART_INF_F;
        #pragma unroll
        for (int w = 0; w < WARPS; ++w) {
            global_m = fmaxf(global_m, partial_m[w]);}
        float global_l = 0.0f;
        float global_a[ITEMS];
        #pragma unroll
        for (int i = 0; i < ITEMS; ++i) {
            global_a[i] = 0.0f;
        }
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
                global_a[i] = fmaf(
                    alpha,
                    partial_a[w][d],
                    global_a[i]
                );
            }
        }
        // 10. 最终归一化
        float inv_l = global_l > 0.0f
                    ? 1.0f / global_l
                    : 0.0f;
        #pragma unroll
        for (int i = 0; i < ITEMS; ++i) {
            O[lane + i * 32] =
                __float2half_rn(
                    global_a[i] * inv_l
                );
        }
    }
}