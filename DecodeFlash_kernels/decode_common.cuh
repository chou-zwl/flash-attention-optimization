#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <stddef.h>
#include <stdint.h>

// Load two adjacent FP16 values as one 32-bit word.
__device__ __forceinline__ uint32_t dec_pair(const half* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}

__device__ __forceinline__ uint32_t dec_pack(half a, half b) {
    return (uint32_t)__half_as_ushort(a)
         | ((uint32_t)__half_as_ushort(b) << 16);
}

__device__ __forceinline__ void dec_mma(
    const uint32_t* a, const uint32_t* b, float* c
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1])
    );
}

// Merge independent warp states for each query head within a CTA.
template<int D, int W, int G>
__device__ void grouped_merge(
    float (&pm)[W][G], float (&pl)[W][G],
    float (&pa)[W][G][D],
    float* M, float* L, float* A,
    int Hq, int splits, int gsize
) {
    __syncthreads();
    int lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;

    for (int g = warp; g < gsize; g += W) {
        float m = -CUDART_INF_F;
        float l = 0;
        float a[D / 32] = {};

        for (int w = 0; w < W; ++w) {
            m = fmaxf(m, pm[w][g]);
        }
        for (int w = 0; w < W; ++w) {
            float t = pl[w][g] > 0 ? expf(pm[w][g] - m) : 0;
            l += t * pl[w][g];
            #pragma unroll
            for (int i = 0; i < D / 32; ++i) {
                a[i] = fmaf(t, pa[w][g][lane + i * 32], a[i]);
            }
        }
        size_t s = ((size_t)blockIdx.y * Hq + blockIdx.x * gsize + g)
                   * splits + blockIdx.z;
        if (lane == 0) {
            M[s] = m;
            L[s] = l;
        }
        #pragma unroll
        for (int i = 0; i < D / 32; ++i) {
            A[s * D + lane + i * 32] = a[i];
        }
    }
}

// Combine partial states across splits and normalize the output.
template<int D>
__global__ void decode_combine(
    const float* __restrict__ M,
    const float* __restrict__ L,
    const float* __restrict__ A,
    half* __restrict__ O,
    int Hq,
    int splits
) {
    static_assert(D == 64 || D == 128);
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
