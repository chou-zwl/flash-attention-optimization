#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <math.h>
using namespace nvcuda;
// V20: FP16 Q/K/V, FP32 output; synchronous loads
constexpr int FA20_N=4096, FA20_D=64, FA20_B=32, FA20_THREADS=128;
__global__ void flashattention_v20_tensor(const half* __restrict__ Q,const half* __restrict__ K,
                                          const half* __restrict__ V,float* __restrict__ O) {
    const int tid=threadIdx.x, warp=tid>>5;
    const int qb=blockIdx.x*FA20_B;
    __shared__ __align__(32) half qh[FA20_B*FA20_D];
    __shared__ __align__(32) half kh[FA20_D*FA20_B]; 
    __shared__ __align__(32) half vh[FA20_B*FA20_D];
    __shared__ __align__(32) half ph[FA20_B*FA20_B];
    __shared__ __align__(32) float scores[FA20_B*FA20_B];
    __shared__ __align__(32) float acc[FA20_B*FA20_D];
    __shared__ float row_m[FA20_B], row_l[FA20_B];
    __shared__ float alpha[FA20_B];
    for(int x=tid;x<FA20_B*FA20_D;x+=FA20_THREADS){
        qh[x]=Q[qb*FA20_D+x];
        acc[x]=0.f;
    }
    if(tid<FA20_B){row_m[tid]=-INFINITY;row_l[tid]=0.f;}
    __syncthreads();
    for(int kb=0;kb<FA20_N;kb+=FA20_B){
        for(int x=tid;x<FA20_B*FA20_D;x+=FA20_THREADS){
            kh[x]=K[kb*FA20_D+x];
            vh[x]=V[kb*FA20_D+x];
        }
        __syncthreads();
        // 4 warps: (row tile, column tile) = (warp/2, warp%2).
        // Each warp computes its own 16x16 block of Q(32x64)*K^T(64x32).
        {
            const int r0=(warp/2)*16, c0=(warp%2)*16;
            wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> a;
            wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::col_major> b;
            wmma::fragment<wmma::accumulator,16,16,16,float> c;
            wmma::fill_fragment(c,0.f);
            for(int d=0;d<FA20_D;d+=16){
                wmma::load_matrix_sync(a,qh+r0*FA20_D+d,FA20_D);
                wmma::load_matrix_sync(b,kh+c0*FA20_D+d,FA20_D);
                wmma::mma_sync(c,a,b,c);
            }
            wmma::store_matrix_sync(scores+r0*FA20_B+c0,c,FA20_B,wmma::mem_row_major);
        }
        __syncthreads();
        // Softmax: 4 lanes per row, 8 scores per lane.
        {
            const int lane=tid&31;
            const int r = (warp * 8) + (lane / 4);
            const int c_base = lane % 4;
            float local_max = -INFINITY;
            for(int j = c_base; j < FA20_B; j += 4) {
                local_max = fmaxf(local_max, scores[r * FA20_B + j] * 0.125f);
            }
            local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffff, local_max, 1));
            local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffff, local_max, 2));
            const float bm = local_max;
            float nm=0.f;
            if(c_base == 0) {
                nm = fmaxf(row_m[r], bm);
                alpha[r] = expf(row_m[r] - nm);
                row_m[r]=nm;
            }
            nm = __shfl_sync(0xffffffff, nm, (lane / 4) * 4);
            float local_sum = 0.f;
            for(int j = c_base; j < FA20_B; j += 4) {
                const float p = expf(scores[r * FA20_B + j] * 0.125f - nm);
                ph[r * FA20_B + j] = __float2half_rn(p);
                local_sum += p;
            }
            local_sum += __shfl_xor_sync(0xffffffff, local_sum, 1);
            local_sum += __shfl_xor_sync(0xffffffff, local_sum, 2);
            if(c_base == 0) {
                row_l[r] = row_l[r] * alpha[r] + local_sum;
            }
        }
        __syncthreads();
        // Scale historical output before loading it into the accumulator fragment.
        for(int x=tid;x<FA20_B*FA20_D;x+=FA20_THREADS){
            acc[x]*=alpha[x/FA20_D];
        }
        __syncthreads();
        // PV: 4 warps own disjoint 16x32 output regions.
        // Each output 16x16 requires two MMA operations along K=32.
        {
            const int r0=(warp/2)*16, colbase=(warp%2)*32;
            for(int col=colbase;col<colbase+32;col+=16){
                wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> a;
                wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::row_major> b;
                wmma::fragment<wmma::accumulator,16,16,16,float> c;
                wmma::load_matrix_sync(c,acc+r0*FA20_D+col,FA20_D,wmma::mem_row_major);
                for(int k=0;k<FA20_B;k+=16){
                    wmma::load_matrix_sync(a,ph+r0*FA20_B+k,FA20_B);
                    wmma::load_matrix_sync(b,vh+k*FA20_D+col,FA20_D);
                    wmma::mma_sync(c,a,b,c);
                }
                wmma::store_matrix_sync(acc+r0*FA20_D+col,c,FA20_D,wmma::mem_row_major);
            }
        }
        __syncthreads();
    }
    for(int x=tid;x<FA20_B*FA20_D;x+=FA20_THREADS)
        O[qb*FA20_D+x]=acc[x]/row_l[x/FA20_D];
}
