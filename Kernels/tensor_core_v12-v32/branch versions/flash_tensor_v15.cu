//16 Lane / Row
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <math.h>

using namespace nvcuda;

// V15:每个Warp处理八行。每行由16个lane处理。每个warp同时处理两行
// 4 independent warps compute non-overlapping WMMA tiles.
// Softmax: 16 lanes per row, 2 rows processed simultaneously.
// Each lane handles 2 scores.
// FP32 IO, FP16 MMA inputs, FP32 accumulation and online softmax.

constexpr int FA15_N = 4096;
constexpr int FA15_D = 64;
constexpr int FA15_B = 32;
constexpr int FA15_THREADS = 128;

__global__ void flashattention_v15_tensor(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O)
{
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int qb = blockIdx.x * FA15_B;

    __shared__ __align__(32) half qh[FA15_B * FA15_D];
    __shared__ __align__(32) half kh[FA15_D * FA15_B];
    __shared__ __align__(32) half vh[FA15_B * FA15_D];
    __shared__ __align__(32) half ph[FA15_B * FA15_B];
    __shared__ __align__(32) float scores[FA15_B * FA15_B];
    __shared__ __align__(32) float pv[FA15_B * FA15_D];
    __shared__ float acc[FA15_B * FA15_D];

    __shared__ float row_m[FA15_B];
    __shared__ float row_l[FA15_B];
    __shared__ float alpha[FA15_B];
   // __shared__ float next_m[FA15_B];

    // --------------------------------------------------
    // 1. Load Q Tile and initialize online softmax state
    // --------------------------------------------------

    for (int x = tid; x < FA15_B * FA15_D;x += FA15_THREADS){
        qh[x] = __float2half_rn(Q[qb * FA15_D + x]);
        acc[x] = 0.f;
    }
    if (tid < FA15_B) {
        row_m[tid] = -INFINITY;
        row_l[tid] = 0.f;
    }
    __syncthreads();
    // --------------------------------------------------
    // 2. Iterate over K/V Tiles
    // --------------------------------------------------
    for (int kb = 0; kb < FA15_N; kb += FA15_B){
        // Load K and V
        for (int x = tid; x < FA15_B * FA15_D;x += FA15_THREADS){
            const int j = x / FA15_D;
            const int d = x % FA15_D;
            // K transposed: [D][B]
            kh[d * FA15_B + j] =__float2half_rn(K[(kb + j) * FA15_D + d]);
            // V: [B][D]
            vh[x] =__float2half_rn(V[(kb + j) * FA15_D + d]);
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

            for (int d = 0; d < FA15_D; d += 16){
                wmma::load_matrix_sync(a,qh + r0 * FA15_D + d,FA15_D);
                wmma::load_matrix_sync(b,kh + d * FA15_B + c0,FA15_B);
                wmma::mma_sync(c, a, b, c);
            }
            wmma::store_matrix_sync(scores + r0 * FA15_B + c0,c,FA15_B,wmma::mem_row_major);
        }
        __syncthreads();
        // --------------------------------------------------
        // 4. V15 Softmax
        //
        // One warp processes 8 rows in 4 iterations.
        // Each iteration handles 2 rows simultaneously.
        //
        // Lane 0-15:  first row
        // Lane 16-31: second row
        //
        // Each lane handles:
        //   column = lane_in_group
        //   column = lane_in_group + 16
        //
        // Warp shuffle width = 16.
        // --------------------------------------------------
        const int group = lane >> 4;
        const int lane16 = lane & 15;
        for (int rr = 0; rr < 4; ++rr){
            const int r = warp * 8 + rr * 2 + group;
            // ----------------------------------------------
            // 4.1 Load two scores per lane
            // ----------------------------------------------
            const float x0 =scores[r * FA15_B + lane16] * 0.125f;
            const float x1 =scores[r * FA15_B + lane16 + 16] * 0.125f;
            // ----------------------------------------------
            // 4.2 Local maximum
            // ----------------------------------------------
            float local_max = fmaxf(x0, x1);
            // ----------------------------------------------
            // 4.3 16-lane subgroup maximum reduction
            // ----------------------------------------------
            for (int offset = 8;offset > 0;offset >>= 1){
                const float other = __shfl_xor_sync(0xffffffff,local_max,offset,16);
                local_max = fmaxf(local_max, other);
            }
            // Every lane in the 16-lane subgroup
            // receives the same maximum.
            const float bm = local_max;
            // ----------------------------------------------
            // 4.4 Update online softmax maximum
            // ----------------------------------------------
            float nm = -INFINITY;
            //float alpha_r = 0.f;
            if (lane16 == 0){
                nm = fmaxf(row_m[r], bm); 
                alpha[r] = expf(row_m[r] - nm);
                row_m[r]=nm;
            }
            // Broadcast within each 16-lane subgroup.
            nm = __shfl_sync(0xffffffff,nm,0,16);
            // ----------------------------------------------
            // 4.5 Calculate two exponential weights
            // ----------------------------------------------
            const float p0 = expf(x0 - nm);
            const float p1 = expf(x1 - nm);
            // Write FP16 weights for Tensor Core PV.
            ph[r * FA15_B + lane16] =__float2half_rn(p0);
            ph[r * FA15_B + lane16 + 16] = __float2half_rn(p1);
            // ----------------------------------------------
            // 4.6 Local sum
            // ----------------------------------------------
            float local_sum = p0 + p1;
            // ----------------------------------------------
            // 4.7 16-lane subgroup sum reduction
            // ----------------------------------------------
            for (int offset = 8;offset > 0;offset >>= 1){
                const float other = __shfl_xor_sync(0xffffffff,local_sum,offset,16);
                local_sum += other;
            }
            // ----------------------------------------------
            // 4.8 Update online softmax denominator
            // ----------------------------------------------
            if (lane16 == 0){
                row_l[r] =row_l[r] * alpha[r] + local_sum;
            }
        }
        __syncthreads();
        // --------------------------------------------------
        // 5. PV: Four warps compute disjoint output regions.
        // --------------------------------------------------
        {
            const int r0 = (warp / 2) * 16;
            const int colbase = (warp % 2) * 32;
            for (int col = colbase;col < colbase + 32;col += 16){
                wmma::fragment<wmma::matrix_a,16, 16, 16,half,wmma::row_major> a;
                wmma::fragment<wmma::matrix_b,16, 16, 16,half,wmma::row_major> b;
                wmma::fragment<wmma::accumulator,16, 16, 16,float> c;
                wmma::fill_fragment(c, 0.f);
                for (int k = 0;k < FA15_B;k += 16){
                    wmma::load_matrix_sync(a,ph + r0 * FA15_B + k,FA15_B);
                    wmma::load_matrix_sync(b,vh + k * FA15_D + col,FA15_D);
                    wmma::mma_sync(c, a, b, c);
                }
                wmma::store_matrix_sync(pv + r0 * FA15_D + col,c,FA15_D,wmma::mem_row_major);
            }
        }
        __syncthreads();
        // --------------------------------------------------
        // 6. Online output accumulation
        // --------------------------------------------------
        for (int x = tid; x < FA15_B * FA15_D;x += FA15_THREADS){
            const int r = x / FA15_D;
            //const int warp_r = r;
            // Recover alpha from old/new maxima.
            //const float alpha_r =expf(row_m[warp_r] - next_m[warp_r]);
            acc[x] =acc[x] * alpha[r] + pv[x];
        }
        __syncthreads();
    }
    for (int x = tid; x < FA15_B * FA15_D;x += FA15_THREADS){
        const int r = x / FA15_D;
        O[qb * FA15_D + x] =acc[x] / row_l[r];
    }
}
