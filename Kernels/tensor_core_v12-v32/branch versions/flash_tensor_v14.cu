#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <math.h>

using namespace nvcuda;
// V14:一个Warp同时只处理一行，32个lane同时负责一个score。每个Warp顺序处理8行
// 4 independent warps compute non-overlapping WMMA tiles.
// Softmax: one warp processes one query row at a time.
// Each lane handles one score, using warp shuffle reductions.
//
// Fixed non-causal attention:
// N = 4096, D = 64
// FP32 IO, FP16 MMA inputs, FP32 accumulation and online softmax.

constexpr int FA14_N = 4096;
constexpr int FA14_D = 64;
constexpr int FA14_B = 32;
constexpr int FA14_THREADS = 128;

__global__ void flashattention_v14_tensor(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O)
{
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int qb = blockIdx.x * FA14_B;
    // --------------------------------------------------
    // Shared Memory
    // --------------------------------------------------
    __shared__ __align__(32) half qh[FA14_B * FA14_D];
    __shared__ __align__(32) half kh[FA14_D * FA14_B];
    __shared__ __align__(32) half vh[FA14_B * FA14_D];
    __shared__ __align__(32) half ph[FA14_B * FA14_B];
    __shared__ __align__(32) float scores[FA14_B * FA14_B];
    __shared__ __align__(32) float pv[FA14_B * FA14_D];

    __shared__ float acc[FA14_B * FA14_D];
    __shared__ float row_m[FA14_B];
    __shared__ float row_l[FA14_B];

    __shared__ float alpha[FA14_B];
    __shared__ float next_m[FA14_B];
    // --------------------------------------------------
    // 1. Load Q Tile and initialize online softmax state
    // --------------------------------------------------
    for (int x = tid; x < FA14_B * FA14_D;x += FA14_THREADS){
        qh[x] = __float2half_rn(Q[qb * FA14_D + x]);
        acc[x] = 0.f;
    }
    if (tid < FA14_B) {
        row_m[tid] = -INFINITY;
        row_l[tid] = 0.f;
    }
    __syncthreads();
    // --------------------------------------------------
    // 2. Iterate over K/V Tiles
    // --------------------------------------------------
    for (int kb = 0; kb < FA14_N; kb += FA14_B){
        // Load K and V
        for (int x = tid; x < FA14_B * FA14_D;x += FA14_THREADS){
            const int j = x / FA14_D;
            const int d = x % FA14_D;
            // K transposed: [D][B]
            kh[d * FA14_B + j] =__float2half_rn(K[(kb + j) * FA14_D + d]);
            // V: [B][D]
            vh[x] =__float2half_rn(V[(kb + j) * FA14_D + d]);
        }

        __syncthreads();
        // --------------------------------------------------
        // 3. QK: Four warps compute four independent 16x16
        //    output tiles.
        // --------------------------------------------------
        {
            const int r0 = (warp / 2) * 16;
            const int c0 = (warp % 2) * 16;
            wmma::fragment<wmma::matrix_a,16, 16, 16,half,wmma::row_major> a;
            wmma::fragment<wmma::matrix_b,16, 16, 16,half,wmma::row_major> b;
            wmma::fragment<wmma::accumulator,16, 16, 16,float> c;
            wmma::fill_fragment(c, 0.f);
            for (int d = 0; d < FA14_D; d += 16)
            {
                wmma::load_matrix_sync(a,qh + r0 * FA14_D + d,FA14_D);
                wmma::load_matrix_sync(b,kh + d * FA14_B + c0,FA14_B);
                wmma::mma_sync(c, a, b, c);
            }
            wmma::store_matrix_sync(scores + r0 * FA14_B + c0,c,FA14_B,wmma::mem_row_major);
        }
        __syncthreads();
        // --------------------------------------------------
        // 4. V14 Softmax:
        for (int rr = 0; rr < 8; ++rr) {
            const int r = warp * 8 + rr;
            // Each lane loads one score.
            float x =scores[r * FA14_B + lane] * 0.125f;
            // ----------------------------------------------
            // 4.1 Warp-level maximum reduction
            // ----------------------------------------------
            float local_max = x;
            for (int offset = 16;offset > 0;offset >>= 1){
                float other = __shfl_down_sync(0xffffffff,local_max,offset);
                local_max = fmaxf(local_max, other);
            }
            // Lane 0 has the maximum.
            // Broadcast it to all lanes.
            const float bm = __shfl_sync(0xffffffff,local_max,0);
            // ----------------------------------------------
            // 4.2 Update online softmax maximum
            // ----------------------------------------------
            float nm = -INFINITY;
            float alpha_r = 0.f;
            if (lane == 0)
            {
                nm = fmaxf(row_m[r], bm);
                alpha_r = expf(row_m[r] - nm);
                next_m[r] = nm;
                alpha[r] = alpha_r;
            }
            // Broadcast updated maximum and alpha.
            nm = __shfl_sync(0xffffffff,nm,0);
            alpha_r = __shfl_sync(0xffffffff,alpha_r,0);
            // ----------------------------------------------
            // 4.3 Parallel exponential calculation
            // ----------------------------------------------
            const float p = expf(x - nm);
            // Each lane writes one probability.
            ph[r * FA14_B + lane] =__float2half_rn(p);
            // ----------------------------------------------
            // 4.4 Warp-level sum reduction
            // ----------------------------------------------
            float local_sum = p;
            for (int offset = 16;offset > 0;offset >>= 1){
                float other = __shfl_down_sync(0xffffffff,local_sum,offset);
                local_sum += other;
            }
            // Lane 0 has the sum.
            const float tile_sum = __shfl_sync(0xffffffff,local_sum,0);
            // ----------------------------------------------
            // 4.5 Update online softmax denominator
            // ----------------------------------------------
            if (lane == 0){
                row_l[r] =row_l[r] * alpha_r + tile_sum;
            }
        }
        __syncthreads();
        // --------------------------------------------------
        // 5. PV: Four warps compute disjoint output regions.
        
        {
            const int r0 = (warp / 2) * 16;
            const int colbase = (warp % 2) * 32;
            for (int col = colbase;col < colbase + 32;col += 16){
                wmma::fragment<wmma::matrix_a,16, 16, 16,half,wmma::row_major> a;
                wmma::fragment<wmma::matrix_b,16, 16, 16,half,wmma::row_major> b;
                wmma::fragment<wmma::accumulator,16, 16, 16,float> c;
                wmma::fill_fragment(c, 0.f);
                for (int k = 0;k < FA14_B;k += 16){
                    wmma::load_matrix_sync(a,ph + r0 * FA14_B + k,FA14_B);
                    wmma::load_matrix_sync(b,vh + k * FA14_D + col,FA14_D);
                    wmma::mma_sync(c, a, b, c);
                }
                wmma::store_matrix_sync(pv + r0 * FA14_D + col,c,FA14_D,wmma::mem_row_major);
            }
        }
     __syncthreads();
        // --------------------------------------------------
        // 6. Online output accumulation
        // --------------------------------------------------
        for (int x = tid; x < FA14_B * FA14_D;
             x += FA14_THREADS){
            const int r = x / FA14_D;
            acc[x] =acc[x] * alpha[r] + pv[x];
        }
        __syncthreads();
        // Update row maximum for next K/V tile.
        if (tid < FA14_B){
            row_m[tid] = next_m[tid];
        }
        __syncthreads();
    }
    // --------------------------------------------------
    // 7. Final normalization and output
    // --------------------------------------------------
    for (int x = tid; x < FA14_B * FA14_D;x += FA14_THREADS){
        const int r = x / FA14_D;
        O[qb * FA14_D + x] =acc[x] / row_l[r];
    }
}
