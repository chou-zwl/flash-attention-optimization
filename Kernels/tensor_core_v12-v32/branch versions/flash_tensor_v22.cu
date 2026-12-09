#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <math.h>
using namespace nvcuda;
// V22: FP16 Q/K/V, FP32 output; cp.async K/V double buffer
constexpr int FA22_N=4096, FA22_D=64, FA22_B=32, FA22_THREADS=128;
static __device__ __forceinline__ void copy16_v22(half* dst,const half* src) {
    unsigned addr=static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(addr), "l"(src) : "memory");
}
__global__ void flashattention_v22_tensor(const half* __restrict__ Q,const half* __restrict__ K,
                                          const half* __restrict__ V,float* __restrict__ O) {
    const int tid=threadIdx.x, warp=tid>>5;
    const int qb=blockIdx.x*FA22_B;
    __shared__ __align__(32) half qh[FA22_B*FA22_D];
    __shared__ __align__(32) half kh[2][FA22_D*FA22_B]; 
    __shared__ __align__(32) half vh[2][FA22_B*FA22_D];
    __shared__ __align__(32) half ph[FA22_B*FA22_B];
    __shared__ __align__(32) float scores[FA22_B*FA22_B];
    __shared__ __align__(32) float acc[FA22_B*FA22_D];
    __shared__ float row_m[FA22_B], row_l[FA22_B];
    __shared__ float alpha[FA22_B];
    for(int x=tid;x<FA22_B*FA22_D;x+=FA22_THREADS){
        qh[x]=Q[qb*FA22_D+x];
        acc[x]=0.f;
    }
    if(tid<FA22_B){row_m[tid]=-INFINITY;row_l[tid]=0.f;}
    __syncthreads();
    for(int x=tid*8;x<FA22_B*FA22_D;x+=FA22_THREADS*8){
        copy16_v22(kh[0]+x,K+(0)*FA22_D+x);
        copy16_v22(vh[0]+x,V+(0)*FA22_D+x);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    for(int kb=0;kb<FA22_N;kb+=FA22_B){
        const int cur=(kb/FA22_B)&1, next=cur^1;
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if(kb+FA22_B<FA22_N){
            for(int x=tid*8;x<FA22_B*FA22_D;x+=FA22_THREADS*8){
                copy16_v22(kh[next]+x,K+(kb+FA22_B)*FA22_D+x);
                copy16_v22(vh[next]+x,V+(kb+FA22_B)*FA22_D+x);
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
        // 4 warps: (row tile, column tile) = (warp/2, warp%2).
        // Each warp computes its own 16x16 block of Q(32x64)*K^T(64x32).
        {
            const int r0=(warp/2)*16, c0=(warp%2)*16;
            wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> a;
            wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::col_major> b;
            wmma::fragment<wmma::accumulator,16,16,16,float> c;
            wmma::fill_fragment(c,0.f);
            for(int d=0;d<FA22_D;d+=16){
                wmma::load_matrix_sync(a,qh+r0*FA22_D+d,FA22_D);
                wmma::load_matrix_sync(b,kh[cur]+c0*FA22_D+d,FA22_D);
                wmma::mma_sync(c,a,b,c);
            }
            wmma::store_matrix_sync(scores+r0*FA22_B+c0,c,FA22_B,wmma::mem_row_major);
        }
        __syncthreads();
        // Softmax: 4 lanes per row, 8 scores per lane.
        {
            const int lane=tid&31;
            const int r = (warp * 8) + (lane / 4);
            const int c_base = lane % 4;
            float local_max = -INFINITY;
            for(int j = c_base; j < FA22_B; j += 4) {
                local_max = fmaxf(local_max, scores[r * FA22_B + j] * 0.125f);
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
            for(int j = c_base; j < FA22_B; j += 4) {
                const float p = expf(scores[r * FA22_B + j] * 0.125f - nm);
                ph[r * FA22_B + j] = __float2half_rn(p);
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
        for(int x=tid;x<FA22_B*FA22_D;x+=FA22_THREADS){
            acc[x]*=alpha[x/FA22_D];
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
                wmma::load_matrix_sync(c,acc+r0*FA22_D+col,FA22_D,wmma::mem_row_major);
                for(int k=0;k<FA22_B;k+=16){
                    wmma::load_matrix_sync(a,ph+r0*FA22_B+k,FA22_B);
                    wmma::load_matrix_sync(b,vh[cur]+k*FA22_D+col,FA22_D);
                    wmma::mma_sync(c,a,b,c);
                }
                wmma::store_matrix_sync(acc+r0*FA22_D+col,c,FA22_D,wmma::mem_row_major);
            }
        }
        __syncthreads();
    }
    for(int x=tid;x<FA22_B*FA22_D;x+=FA22_THREADS)
        O[qb*FA22_D+x]=acc[x]/row_l[x/FA22_D];
}
