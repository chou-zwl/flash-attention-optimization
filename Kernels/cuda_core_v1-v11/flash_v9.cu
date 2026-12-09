// V9: V7 baseline + four-way independent P x V accumulators
#include <cuda_runtime.h>
#include <math.h>
//一个CTA负责4个Q
constexpr int N = 4096;
constexpr int D = 64;
constexpr int BC = 64;
constexpr int THREADS = 128;
constexpr int BQ = 4;
// K Tile 每行增加 4 个 float，保持 16B 对齐并缓解跨行 Bank Conflict
constexpr int K_STRIDE = D + 4;

// 16 Bytes GMEM -> SMEM
// 此版本针对 SM80+，例如 RTX 3090（SM86）
__device__ __forceinline__
void cp_async_16(void* smem, const void* gmem) {
    unsigned int shared_addr =
        static_cast<unsigned int>(
            __cvta_generic_to_shared(smem)
        );

    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 16;"
        ::
        "r"(shared_addr), "l"(gmem)
        : "memory"
    );
}

// V9: Warp-per-Query; each lane processes two keys separated by 32.
// One CTA handles four queries (one query per warp).
__global__ void flashattention_v9(const float* Q, const float* K,
                                  const float* V, float* O) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int q_base = blockIdx.x * BQ;
    const int q = q_base + warp;

    static_assert(THREADS == BQ * 32, "One warp per query");
    static_assert(BC == 64 && D == 64, "This mapping requires BC=D=64");

    __shared__ float Q_tile[BQ][D];
    __shared__ float K_tile[BC * K_STRIDE];
    __shared__ float V_tile[BC * D];
    __shared__ float weights[BQ][BC];

    for (int i = tid; i < BQ * D; i += THREADS) {
        Q_tile[i / D][i % D] = Q[(q_base + i / D) * D + i % D];
    }
    __syncthreads();

    // Each warp owns one query and its online-softmax state.
    float m = -INFINITY;
    float l = 0.0f;
    // Each lane accumulates two output features.
    float out0 = 0.0f;
    float out1 = 0.0f;
    const int key0 = lane;
    const int key1 = lane + 32;
    constexpr unsigned MASK = 0xffffffffu;

    for (int block = 0; block < N / BC; ++block) {
        // Preserve the original cp.async loading and K padding.
        for (int i = tid * 4; i < BC * D; i += 4 * THREADS) {
            const int row = i / D;
            const int col = i % D;
            cp_async_16(&K_tile[row * K_STRIDE + col],
                        &K[(block * BC + row) * D + col]);
        }
        for (int i = tid * 4; i < BC * D; i += 4 * THREADS) {
            const int row = i / D;
            const int col = i % D;
            cp_async_16(&V_tile[i],
                        &V[(block * BC + row) * D + col]);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();

        float score0 = 0.0f;
        float score1 = 0.0f;
        #pragma unroll
        for (int d = 0; d < D; ++d) {
            const float qv = Q_tile[warp][d];
            score0 = fmaf(qv, K_tile[key0 * K_STRIDE + d], score0);
            score1 = fmaf(qv, K_tile[key1 * K_STRIDE + d], score1);
        }
        const float scale = rsqrtf(static_cast<float>(D));
        score0 *= scale;
        score1 *= scale;

        // Warp-wide max over 64 scores (2 per lane).
        float tile_max = fmaxf(score0, score1);
        for (int offset = 16; offset > 0; offset >>= 1) {
            tile_max = fmaxf(tile_max,
                __shfl_down_sync(MASK, tile_max, offset));
        }
        tile_max = __shfl_sync(MASK, tile_max, 0);

        const float new_m = fmaxf(m, tile_max);
        const float alpha = expf(m - new_m);
        const float w0 = expf(score0 - new_m);
        const float w1 = expf(score1 - new_m);
        m = new_m;

        // Each warp owns its weight row, so no CTA-wide sync is needed.
        weights[warp][key0] = w0;
        weights[warp][key1] = w1;
        __syncwarp(MASK);

        // V9: four independent accumulation chains for P x V.
        // Load four weights and eight V values before their FMAs.
        // BC=64, so every iteration processes four consecutive keys.
        float acc00 = 0.0f, acc01 = 0.0f;
        float acc10 = 0.0f, acc11 = 0.0f;
        float acc20 = 0.0f, acc21 = 0.0f;
        float acc30 = 0.0f, acc31 = 0.0f;

        #pragma unroll 1
        for (int k = 0; k < BC; k += 4) {
            // Independent shared loads: give the scheduler more
            // opportunities to overlap memory operations with FMAs.
            const float w0k = weights[warp][k + 0];
            const float w1k = weights[warp][k + 1];
            const float w2k = weights[warp][k + 2];
            const float w3k = weights[warp][k + 3];

            const float v00 = V_tile[(k + 0) * D + lane];
            const float v01 = V_tile[(k + 0) * D + lane + 32];
            const float v10 = V_tile[(k + 1) * D + lane];
            const float v11 = V_tile[(k + 1) * D + lane + 32];
            const float v20 = V_tile[(k + 2) * D + lane];
            const float v21 = V_tile[(k + 2) * D + lane + 32];
            const float v30 = V_tile[(k + 3) * D + lane];
            const float v31 = V_tile[(k + 3) * D + lane + 32];

            acc00 = fmaf(w0k, v00, acc00);
            acc01 = fmaf(w0k, v01, acc01);
            acc10 = fmaf(w1k, v10, acc10);
            acc11 = fmaf(w1k, v11, acc11);
            acc20 = fmaf(w2k, v20, acc20);
            acc21 = fmaf(w2k, v21, acc21);
            acc30 = fmaf(w3k, v30, acc30);
            acc31 = fmaf(w3k, v31, acc31);
        }

        // Four partial sums per output dimension.
        // Floating-point addition order differs from V7; validate
        // numerically using a tolerance rather than bitwise equality.
        const float acc0 = ((acc00 + acc10) + acc20) + acc30;
        const float acc1 = ((acc01 + acc11) + acc21) + acc31;
        out0 = alpha * out0 + acc0;
        out1 = alpha * out1 + acc1;

        // Warp-wide sum over 64 unnormalized weights.
        float tile_sum = w0 + w1;
        for (int offset = 16; offset > 0; offset >>= 1) {
            tile_sum += __shfl_down_sync(MASK, tile_sum, offset);
        }
        tile_sum = __shfl_sync(MASK, tile_sum, 0);
        l = alpha * l + tile_sum;

        // All warps finish reading K/V before the next tile overwrites them.
        __syncthreads();
    }

    O[q * D + lane] = out0 / l;
    O[q * D + lane + 32] = out1 / l;
}
