#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <math.h>
using namespace nvcuda;

// V23: V19 PV accumulation + V18 K layout + V22 FP16 cp.async KV double buffer.
constexpr int FA23_N=4096,FA23_D=64,FA23_B=32,FA23_THREADS=128;
static __device__ __forceinline__ void copy16_v23(half* dst,const half* src){
    unsigned addr=static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(addr),"l"(src):"memory");
}
__global__ void flashattention_v23_tensor(const half* __restrict__ Q,const half* __restrict__ K,
                                          const half* __restrict__ V,float* __restrict__ O){
    const int tid=threadIdx.x,warp=tid>>5,qb=blockIdx.x*FA23_B;
    __shared__ __align__(32) half qh[FA23_B*FA23_D];
    __shared__ __align__(32) half kh[2][FA23_D*FA23_B];
    __shared__ __align__(32) half vh[2][FA23_B*FA23_D];
    __shared__ __align__(32) half ph[FA23_B*FA23_B];
    __shared__ __align__(32) float scores[FA23_B*FA23_B];
    __shared__ __align__(32) float pv[FA23_B*FA23_D];
    __shared__ float acc[FA23_B*FA23_D];
    __shared__ float row_m[FA23_B],row_l[FA23_B],alpha[FA23_B];

    for(int x=tid;x<FA23_B*FA23_D;x+=FA23_THREADS){qh[x]=Q[qb*FA23_D+x];acc[x]=0.f;}
    if(tid<FA23_B){row_m[tid]=-INFINITY;row_l[tid]=0.f;}
    __syncthreads();

    // Prefetch K/V tile 0 into buffer 0.
    for(int x=tid*8;x<FA23_B*FA23_D;x+=FA23_THREADS*8){
        copy16_v23(kh[0]+x,K+x);
        copy16_v23(vh[0]+x,V+x);
    }
    asm volatile("cp.async.commit_group;":::"memory");

    for(int kb=0;kb<FA23_N;kb+=FA23_B){
        const int cur=(kb/FA23_B)&1,next=cur^1;
        asm volatile("cp.async.wait_group 0;":::"memory");
        __syncthreads();

        // Prefetch the next K/V tile while the current tile is consumed.
        if(kb+FA23_B<FA23_N){
            for(int x=tid*8;x<FA23_B*FA23_D;x+=FA23_THREADS*8){
                copy16_v23(kh[next]+x,K+(kb+FA23_B)*FA23_D+x);
                copy16_v23(vh[next]+x,V+(kb+FA23_B)*FA23_D+x);
            }
            asm volatile("cp.async.commit_group;":::"memory");
        }

        // QK: each warp computes one 16x16 score tile; K is row-major [B][D],
        // loaded as column-major K^T without a physical transpose.
        {
            const int r0=(warp/2)*16,c0=(warp%2)*16;
            wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major>a;
            wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::col_major>b;
            wmma::fragment<wmma::accumulator,16,16,16,float>c;
            wmma::fill_fragment(c,0.f);
            for(int d=0;d<FA23_D;d+=16){
                wmma::load_matrix_sync(a,qh+r0*FA23_D+d,FA23_D);
                wmma::load_matrix_sync(b,kh[cur]+c0*FA23_D+d,FA23_D);
                wmma::mma_sync(c,a,b,c);
            }
            wmma::store_matrix_sync(scores+r0*FA23_B+c0,c,FA23_B,wmma::mem_row_major);
        }
        __syncthreads();

        // Softmax: 4 lanes per row, 8 scores per lane.
        {
            const int lane=tid&31,r=warp*8+lane/4,c_base=lane%4;
            float local_max=-INFINITY;
            for(int j=c_base;j<FA23_B;j+=4)local_max=fmaxf(local_max,scores[r*FA23_B+j]*0.125f);
            local_max=fmaxf(local_max,__shfl_xor_sync(0xffffffff,local_max,1));
            local_max=fmaxf(local_max,__shfl_xor_sync(0xffffffff,local_max,2));
            const float bm=local_max;
            float nm=0.f;
            if(c_base==0){
                nm=fmaxf(row_m[r],bm);
                alpha[r]=expf(row_m[r]-nm);
                row_m[r]=nm;
            }
            nm=__shfl_sync(0xffffffff,nm,(lane/4)*4);
            float local_sum=0.f;
            for(int j=c_base;j<FA23_B;j+=4){
                const float p=expf(scores[r*FA23_B+j]*0.125f-nm);
                ph[r*FA23_B+j]=__float2half_rn(p);
                local_sum+=p;
            }
            local_sum+=__shfl_xor_sync(0xffffffff,local_sum,1);
            local_sum+=__shfl_xor_sync(0xffffffff,local_sum,2);
            if(c_base==0)row_l[r]=row_l[r]*alpha[r]+local_sum;
        }
        __syncthreads();

        // V19-style PV: compute a fresh tile, store to pv, then update acc.
        {
            const int r0=(warp/2)*16,colbase=(warp%2)*32;
            for(int col=colbase;col<colbase+32;col+=16){
                wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major>a;
                wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::row_major>b;
                wmma::fragment<wmma::accumulator,16,16,16,float>c;
                wmma::fill_fragment(c,0.f);
                for(int k=0;k<FA23_B;k+=16){
                    wmma::load_matrix_sync(a,ph+r0*FA23_B+k,FA23_B);
                    wmma::load_matrix_sync(b,vh[cur]+k*FA23_D+col,FA23_D);
                    wmma::mma_sync(c,a,b,c);
                }
                wmma::store_matrix_sync(pv+r0*FA23_D+col,c,FA23_D,wmma::mem_row_major);
            }
        }
        __syncthreads();
        for(int x=tid;x<FA23_B*FA23_D;x+=FA23_THREADS){
            const int r=x/FA23_D;
            acc[x]=acc[x]*alpha[r]+pv[x];
        }
        __syncthreads();
    }
    for(int x=tid;x<FA23_B*FA23_D;x+=FA23_THREADS)
        O[qb*FA23_D+x]=acc[x]/row_l[x/FA23_D];
}
