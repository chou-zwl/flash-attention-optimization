#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <stddef.h>
#include <stdint.h>

template<int D, int WARPS>
__global__ void decode_splitkv_v4(
    const half* __restrict__ Q,
    const half* __restrict__ K,
    const half* __restrict__ V,
    float* __restrict__ M,
    float* __restrict__ L,
    float* __restrict__ A,
    int Hq,
    int Hkv,
    int Nkv,
    int splits,
    float scale
) {
    static_assert(D == 32 || D == 64 || D == 128);
    static_assert(WARPS > 0 && WARPS <= 32);
    constexpr int ITEMS = D / 32;
    constexpr unsigned MASK = 0xffffffffu;
    // 1. Grid 任务划分
    int batch    = blockIdx.y;
    int q_head   = blockIdx.x;
    int split_id = blockIdx.z;
    int lane = threadIdx.x % 32;
    int warp_id = threadIdx.x / 32;
    
    // 2. GQA Head 映射
    int group_size = Hq / Hkv;
    int kv_head = q_head / group_size;
    // 3. Q地址偏移
    size_t q_offset =((size_t)batch * Hq + q_head) * D;
    Q += q_offset;
    // 4. K/V 地址偏移
    size_t kv_offset =((size_t)batch * Hkv + kv_head)* Nkv * D;
    K += kv_offset;
    V += kv_offset;
    //sPlit区间
    int kv_start =(int)((int64_t)split_id * Nkv / splits);
    int kv_end =(int)((int64_t)(split_id + 1) * Nkv / splits);
    //workspace地址偏移
    size_t state_offset =((size_t)batch * Hq + q_head)* splits + split_id;
    size_t a_offset = state_offset * D;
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
    for (int j = kv_start +warp_id; j < kv_end; j += WARPS) {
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
        // 10. 写入未归一化局部状态
        if (lane == 0) {
          M[state_offset] = global_m;
          L[state_offset] = global_l;
       }
       #pragma unroll
       for (int i = 0; i < ITEMS; ++i) {
           int d = lane + i * 32;
           A[a_offset + d] = global_a[i];
       }
    }
}

template<int D>
__global__ void decode_combine_v4(
    const float* __restrict__ M,
    const float* __restrict__ L,
    const float* __restrict__ A,
    half* __restrict__ O,
    int Hq,
    int splits
) {
    static_assert(D == 32 || D == 64 || D == 128);
    int batch  = blockIdx.y;
    int q_head = blockIdx.x;
    int d      = threadIdx.x;
    // 1. 地址偏移
    size_t head_offset =(size_t)batch * Hq + q_head;
    size_t state_offset =head_offset * splits;
    M += state_offset;
    L += state_offset;
    A += state_offset * D;
    O += head_offset * D;
    // 2. Dynamic Shared Memory
    extern __shared__ float weight[];
    // 3. Thread 0 计算全局权重
    if (d == 0) {
        // 3.1 全局最大值
        float global_m = -CUDART_INF_F;
        for (int s = 0; s < splits; ++s) {
            global_m = fmaxf(global_m, M[s]);
        }
        // 3.2 缩放系数与全局指数和
        float global_l = 0.0f;
        for (int s = 0; s < splits; ++s) {
            float alpha = 0.0f;
            float ls = L[s];
            if (ls > 0.0f) {
                alpha = expf(M[s] - global_m);
            }
            weight[s] = alpha;
            global_l = fmaf(alpha, ls, global_l);
        }
        // 3.3 将归一化融入权重
        float inv_l = global_l > 0.0f? 1.0f / global_l: 0.0f;
        for (int s = 0; s < splits; ++s) {
            weight[s] *= inv_l;
        }
    }
    // 4. 等待所有权重计算完成
    __syncthreads();
    // 5. 并行合并输出累加器
    float acc = 0.0f;
    for (int s = 0; s < splits; ++s) {
        acc = fmaf(weight[s],A[(size_t)s * D + d],acc);
    }
    // 6. FP16 输出
    O[d] = __float2half_rn(acc);
}
