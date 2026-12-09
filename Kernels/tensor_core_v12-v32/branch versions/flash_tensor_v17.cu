#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <math.h>
using namespace nvcuda;
// V17: 删除pv数组，shared内存降到26.375kb.
// Fixed non-causal attention N=4096, D=64; FP32 IO, FP16 MMA inputs,
constexpr int FA17_N=4096, FA17_D=64, FA17_B=32, FA17_THREADS=128;
__global__ void flashattention_v17_tensor(const float* __restrict__ Q,
                                           const float* __restrict__ K,
                                           const float* __restrict__ V,
                                           float* __restrict__ O) {
    const int tid=threadIdx.x, warp=tid>>5;
    const int qb=blockIdx.x*FA17_B;
    __shared__ __align__(32) half qh[FA17_B*FA17_D];
    __shared__ __align__(32) half kh[FA17_D*FA17_B]; // K transposed: [D][B]
    __shared__ __align__(32) half vh[FA17_B*FA17_D];
    __shared__ __align__(32) half ph[FA17_B*FA17_B];
    __shared__ __align__(32) float scores[FA17_B*FA17_B];
    __shared__ __align__(32) float acc[FA17_B*FA17_D];
    __shared__ float row_m[FA17_B], row_l[FA17_B];
    __shared__ float alpha[FA17_B];
    for(int x=tid;x<FA17_B*FA17_D;x+=FA17_THREADS){
        qh[x]=__float2half_rn(Q[qb*FA17_D+x]);
        acc[x]=0.f;
    }
    if(tid<FA17_B){row_m[tid]=-INFINITY;row_l[tid]=0.f;}
    __syncthreads();
    for(int kb=0;kb<FA17_N;kb+=FA17_B){
        for(int x=tid;x<FA17_B*FA17_D;x+=FA17_THREADS){
            const int j=x/FA17_D, d=x%FA17_D;
            kh[d*FA17_B+j]=__float2half_rn(K[(kb+j)*FA17_D+d]);
            vh[x]=__float2half_rn(V[(kb+j)*FA17_D+d]);
        }
        __syncthreads();
        // 4 warps: (row tile, column tile) = (warp/2, warp%2).
        // Each warp computes its own 16x16 block of Q(32x64)*K^T(64x32).
        {
            const int r0=(warp/2)*16, c0=(warp%2)*16;
            wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> a;
            wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::row_major> b;
            wmma::fragment<wmma::accumulator,16,16,16,float> c;
            wmma::fill_fragment(c,0.f);
            for(int d=0;d<FA17_D;d+=16){
                wmma::load_matrix_sync(a,qh+r0*FA17_D+d,FA17_D);
                wmma::load_matrix_sync(b,kh+d*FA17_B+c0,FA17_B);
                wmma::mma_sync(c,a,b,c);
            }
            wmma::store_matrix_sync(scores+r0*FA17_B+c0,c,FA17_B,wmma::mem_row_major);
        }
        __syncthreads();
        // Softmax: 4 lanes per row, 8 scores per lane.
        {
            const int lane=tid&31;
            const int r = (warp * 8) + (lane / 4);
            const int c_base = lane % 4;
            float local_max = -INFINITY;
            for(int j = c_base; j < FA17_B; j += 4) {
                local_max = fmaxf(local_max, scores[r * FA17_B + j] * 0.125f);
            }
            local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffff, local_max, 1));
            local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffff, local_max, 2));
            const float bm = local_max;
            float nm;
            if(c_base == 0) {
                nm = fmaxf(row_m[r], bm);
                alpha[r] = expf(row_m[r] - nm);
                row_m[r]=nm; // 记录供后面 acc 更新使用
            }
            nm = __shfl_sync(0xffffffff, nm, (lane / 4) * 4);
            float local_sum = 0.f;
            for(int j = c_base; j < FA17_B; j += 4) {
                const float p = expf(scores[r * FA17_B + j] * 0.125f - nm);
                ph[r * FA17_B + j] = __float2half_rn(p);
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
        for(int x=tid;x<FA17_B*FA17_D;x+=FA17_THREADS){
            acc[x]*=alpha[x/FA17_D];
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
                wmma::load_matrix_sync(c,acc+r0*FA17_D+col,FA17_D,wmma::mem_row_major);
                for(int k=0;k<FA17_B;k+=16){
                    wmma::load_matrix_sync(a,ph+r0*FA17_B+k,FA17_B);
                    wmma::load_matrix_sync(b,vh+k*FA17_D+col,FA17_D);
                    wmma::mma_sync(c,a,b,c);
                }
                wmma::store_matrix_sync(acc+r0*FA17_D+col,c,FA17_D,wmma::mem_row_major);
            }
        }
        __syncthreads();
    }
    for(int x=tid;x<FA17_B*FA17_D;x+=FA17_THREADS)
        O[qb*FA17_D+x]=acc[x]/row_l[x/FA17_D];
}
