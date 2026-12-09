#include <cuda_runtime.h>
#include <math.h>

// V8: Warp-per-Query + Register Weights + Warp Shuffle
// N = 4096, D = 64, BC = 64
// One CTA handles 4 queries, one warp per query.

constexpr int N = 4096;
constexpr int D = 64;
constexpr int BC = 64;
constexpr int THREADS = 128;
constexpr int BQ = 4;

// K Tile padding, inherited from V7.
constexpr int K_STRIDE = D + 4;

// 16-byte asynchronous copy: GMEM -> SMEM
// Requires SM80+.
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

__global__ void flashattention_v8(const float* Q,const float* K,const float* V,float* O) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int q_base = blockIdx.x * BQ;
    const int q = q_base + warp;
    static_assert(THREADS == BQ * 32,
                  "One warp per query");
    static_assert(BC == 64 && D == 64,
                  "This mapping requires BC=D=64");
    // Shared Memory: Q, K, V only.
    // V8 removes weights[BQ][BC].
    __shared__ float Q_tile[BQ][D];
    __shared__ float K_tile[BC * K_STRIDE];
    __shared__ float V_tile[BC * D];
    // Load Q Tile.
    for (int i = tid; i < BQ * D; i += THREADS) {
        Q_tile[i / D][i % D] =
            Q[(q_base + i / D) * D + i % D];
    }
    __syncthreads();
    // Each warp owns one query.
    float m = -INFINITY;
    float l = 0.0f;
    // Each lane owns two output dimensions.
    float out0 = 0.0f;
    float out1 = 0.0f;
    // Each lane processes two keys separated by 32.
    const int key0 = lane;
    const int key1 = lane + 32;
    constexpr unsigned MASK = 0xffffffffu;
    for (int block = 0; block < N / BC; ++block) {
        // ---------------------------------------
        // 1. Load K Tile using cp.async
        // ----------------------------------------
        for (int i = tid * 4;
             i < BC * D;
             i += 4 * THREADS) {
            const int row = i / D;
            const int col = i % D;
            cp_async_16(
                &K_tile[row * K_STRIDE + col],
                &K[(block * BC + row) * D + col]
            );
        }    
        // 2. Load V Tile using cp.async
        for (int i = tid * 4;
             i < BC * D;
             i += 4 * THREADS) {
            const int row = i / D;
            const int col = i % D;
            cp_async_16(&V_tile[i],&V[(block * BC + row) * D + col]);
        }
        asm volatile("cp.async.commit_group;"::: "memory");
        asm volatile("cp.async.wait_group 0;"::: "memory");
        __syncthreads();
        // ----------------------------------------
        // 3. QK: each lane computes two scores
        // ----------------------------------------
        float score0 = 0.0f;
        float score1 = 0.0f;
        #pragma unroll
        for (int d = 0; d < D; ++d) {
            const float qv = Q_tile[warp][d];
            score0 = fmaf(qv,K_tile[key0 * K_STRIDE + d],score0);
            score1 = fmaf(qv,K_tile[key1 * K_STRIDE + d],score1);
        }
        const float scale =
            rsqrtf(static_cast<float>(D));
        score0 *= scale;
        score1 *= scale;
        // ----------------------------------------
        // 4. Warp-wide max over 64 scores
        // ----------------------------------------
        float tile_max = fmaxf(score0, score1);
        for (int offset = 16;
             offset > 0;
             offset >>= 1) {
            tile_max = fmaxf(
                tile_max,
                __shfl_down_sync(
                    MASK, tile_max, offset
                )
            );
        }
        tile_max = __shfl_sync(
            MASK, tile_max, 0
        );
        // ----------------------------------------
        // 5. Online Softmax
        // ----------------------------------------
        const float new_m = fmaxf(m, tile_max);
        const float alpha = expf(m - new_m);
        // V8: weights remain in registers.
        const float w0 = expf(score0 - new_m);
        const float w1 = expf(score1 - new_m);
        m = new_m;
        // ----------------------------------------
        // 6. P x V: register weight + warp shuffle
        // ----------------------------------------
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        #pragma unroll 4
        for (int k = 0; k < BC; ++k) {
            // k = 0..31  -> broadcast w0
            // k = 32..63 -> broadcast w1
            // All lanes request the same source lane.
            const int src_lane = k & 31;
            const float weight =(k < 32)? 
            __shfl_sync(MASK, w0, src_lane): __shfl_sync(MASK, w1, src_lane);
            // V Tile is still read from Shared Memory.
            acc0 = fmaf(weight,V_tile[k * D + lane],acc0);
            acc1 = fmaf(weight,V_tile[k * D + lane + 32],acc1);
        }
        out0 = alpha * out0 + acc0;
        out1 = alpha * out1 + acc1;
        // ----------------------------------------
        // 7. Warp-wide sum of 64 weights
        // ----------------------------------------
        float tile_sum = w0 + w1;
        for (int offset = 16;offset > 0;offset >>= 1) {
            tile_sum += __shfl_down_sync(
                MASK, tile_sum, offset
            );
        }
        tile_sum = __shfl_sync(
            MASK, tile_sum, 0
        );
        l = alpha * l + tile_sum;
        __syncthreads();
    }

    O[q * D + lane] = out0 / l;
    O[q * D + lane + 32] = out1 / l;
}
