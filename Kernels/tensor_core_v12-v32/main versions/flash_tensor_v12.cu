#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <math.h>
using namespace nvcuda;
//单线程处理一行score，只用到前32个线程
// V13: 4 independent warps compute non-overlapping WMMA tiles.
// Fixed non-causal attention N=4096, D=64; FP32 IO, FP16 MMA inputs,
// FP32 accumulation and online softmax state.
constexpr int FA13_N=4096, FA13_D=64, FA13_B=32, FA13_THREADS=128;
__global__ void flashattention_v12_tensor(const float* __restrict__ Q,
                                           const float* __restrict__ K,
                                           const float* __restrict__ V,
                                           float* __restrict__ O) {
    const int tid=threadIdx.x, warp=tid>>5;
    const int qb=blockIdx.x*FA13_B;
    __shared__ __align__(32) half qh[FA13_B*FA13_D];
    __shared__ __align__(32) half kh[FA13_D*FA13_B]; // K transposed: [D][B]
    __shared__ __align__(32) half vh[FA13_B*FA13_D];
    __shared__ __align__(32) half ph[FA13_B*FA13_B];
    __shared__ __align__(32) float scores[FA13_B*FA13_B];
    __shared__ __align__(32) float pv[FA13_B*FA13_D];
    __shared__ float acc[FA13_B*FA13_D];
    __shared__ float row_m[FA13_B], row_l[FA13_B];
    __shared__ float alpha[FA13_B], next_m[FA13_B];

    for(int x=tid;x<FA13_B*FA13_D;x+=FA13_THREADS){
        qh[x]=__float2half_rn(Q[qb*FA13_D+x]);
        acc[x]=0.f;
    }
    if(tid<FA13_B){row_m[tid]=-INFINITY;row_l[tid]=0.f;}
    __syncthreads();

    for(int kb=0;kb<FA13_N;kb+=FA13_B){
        for(int x=tid;x<FA13_B*FA13_D;x+=FA13_THREADS){
            const int j=x/FA13_D, d=x%FA13_D;
            kh[d*FA13_B+j]=__float2half_rn(K[(kb+j)*FA13_D+d]);
            vh[x]=__float2half_rn(V[(kb+j)*FA13_D+d]);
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
            for(int d=0;d<FA13_D;d+=16){
                wmma::load_matrix_sync(a,qh+r0*FA13_D+d,FA13_D);
                wmma::load_matrix_sync(b,kh+d*FA13_B+c0,FA13_B);
                wmma::mma_sync(c,a,b,c);
            }
            wmma::store_matrix_sync(scores+r0*FA13_B+c0,c,FA13_B,wmma::mem_row_major);
        }
        __syncthreads();

        // One thread per Q row; compute stable online softmax for this K tile.
        if(tid<FA13_B){
            const int r=tid;
            float bm=-INFINITY;
            for(int j=0;j<FA13_B;j++)
                bm=fmaxf(bm,scores[r*FA13_B+j]*0.125f);
            const float nm=fmaxf(row_m[r],bm);
            const float scale=expf(row_m[r]-nm);
            float sum=0.f;
            for(int j=0;j<FA13_B;j++){
                const float p=expf(scores[r*FA13_B+j]*0.125f-nm);
                ph[r*FA13_B+j]=__float2half_rn(p);
                sum+=p;
            }
            alpha[r]=scale;
            next_m[r]=nm;
            row_l[r]=row_l[r]*scale+sum;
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
                wmma::fill_fragment(c,0.f);
                for(int k=0;k<FA13_B;k+=16){
                    wmma::load_matrix_sync(a,ph+r0*FA13_B+k,FA13_B);
                    wmma::load_matrix_sync(b,vh+k*FA13_D+col,FA13_D);
                    wmma::mma_sync(c,a,b,c);
                }
                wmma::store_matrix_sync(pv+r0*FA13_D+col,c,FA13_D,wmma::mem_row_major);
            }
        }
        __syncthreads();
        for(int x=tid;x<FA13_B*FA13_D;x+=FA13_THREADS){
            const int r=x/FA13_D;
            acc[x]=acc[x]*alpha[r]+pv[x];
        }
        __syncthreads();
        if(tid<FA13_B)row_m[tid]=next_m[tid];
        __syncthreads();
    }
    for(int x=tid;x<FA13_B*FA13_D;x+=FA13_THREADS)
        O[qb*FA13_D+x]=acc[x]/row_l[x/FA13_D];
}
