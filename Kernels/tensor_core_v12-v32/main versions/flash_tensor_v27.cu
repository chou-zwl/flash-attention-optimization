#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <math.h>
using namespace nvcuda;

// V27: V23 + padding for scores (FP32) and ph (FP16).
constexpr int FA26_B=32,FA26_THREADS=128;
constexpr int FA26_SS=FA26_B+4,FA26_PS=FA26_B+8;
static __device__ __forceinline__ void copy16_v26(half* dst,const half* src){
    unsigned addr=static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(addr),"l"(src):"memory");
}
template<int FA26_D> struct alignas(32) Shared27 {
    alignas(32) half qh[FA26_B*FA26_D];
    alignas(32) half kh[2][FA26_D*FA26_B];
    alignas(32) half vh[2][FA26_B*FA26_D];
    alignas(32) half ph[FA26_B*FA26_PS];
    alignas(32) float scores[FA26_B*FA26_SS];
    alignas(32) float pv[FA26_B*FA26_D];
    float acc[FA26_B*FA26_D];
    float row_m[FA26_B],row_l[FA26_B],alpha[FA26_B];

};
template<int FA26_D>
__global__ void flashattention_v27_tensor(const half* __restrict__ Q,const half* __restrict__ K,
                                          const half* __restrict__ V,float* __restrict__ O, int N) {
    const size_t offset=(size_t(blockIdx.z)*gridDim.y+blockIdx.y)*N*FA26_D;
    Q+=offset; K+=offset; V+=offset; O+=offset;

    const int tid=threadIdx.x,warp=tid>>5,qb=blockIdx.x*FA26_B;
    extern __shared__ __align__(32) unsigned char storage[];
    auto& sm=*reinterpret_cast<Shared27<FA26_D>*>(storage);
    auto& qh=sm.qh;
    auto& kh=sm.kh;
    auto& vh=sm.vh;
    auto& ph=sm.ph;
    auto& scores=sm.scores;
    auto& pv=sm.pv;
    auto& acc=sm.acc;
    auto& row_m=sm.row_m;
    auto& row_l=sm.row_l;
    auto& alpha=sm.alpha;

    for(int x=tid;x<FA26_B*FA26_D;x+=FA26_THREADS){qh[x]=Q[qb*FA26_D+x];acc[x]=0.f;}
    if(tid<FA26_B){row_m[tid]=-INFINITY;row_l[tid]=0.f;}
    __syncthreads();

    // Prefetch K/V tile 0 into buffer 0.
    for(int x=tid*8;x<FA26_B*FA26_D;x+=FA26_THREADS*8){
        copy16_v26(kh[0]+x,K+x);
        copy16_v26(vh[0]+x,V+x);
    }
    asm volatile("cp.async.commit_group;":::"memory");

    for(int kb=0;kb<N;kb+=FA26_B){
        const int cur=(kb/FA26_B)&1,next=cur^1;
        asm volatile("cp.async.wait_group 0;":::"memory");
        __syncthreads();

        // Prefetch the next K/V tile while the current tile is consumed.
        if(kb+FA26_B<N){
            for(int x=tid*8;x<FA26_B*FA26_D;x+=FA26_THREADS*8){
                copy16_v26(kh[next]+x,K+(kb+FA26_B)*FA26_D+x);
                copy16_v26(vh[next]+x,V+(kb+FA26_B)*FA26_D+x);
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
            for(int d=0;d<FA26_D;d+=16){
                wmma::load_matrix_sync(a,qh+r0*FA26_D+d,FA26_D);
                wmma::load_matrix_sync(b,kh[cur]+c0*FA26_D+d,FA26_D);
                wmma::mma_sync(c,a,b,c);
            }
            wmma::store_matrix_sync(scores+r0*FA26_SS+c0,c,FA26_SS,wmma::mem_row_major);
        }
        __syncthreads();

        // Softmax: 4 lanes per row, 8 scores per lane.
        {
            const int lane=tid&31,r=warp*8+lane/4,c_base=lane%4;
            float local_max=-INFINITY;
            for(int j=c_base;j<FA26_B;j+=4)local_max=fmaxf(local_max,scores[r*FA26_SS+j]*rsqrtf(float(FA26_D)));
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
            for(int j=c_base;j<FA26_B;j+=4){
                const float p=expf(scores[r*FA26_SS+j]*rsqrtf(float(FA26_D))-nm);
                ph[r*FA26_PS+j]=__float2half_rn(p);
                local_sum+=p;
            }
            local_sum+=__shfl_xor_sync(0xffffffff,local_sum,1);
            local_sum+=__shfl_xor_sync(0xffffffff,local_sum,2);
            if(c_base==0)row_l[r]=row_l[r]*alpha[r]+local_sum;
        }
        __syncthreads();

        // V19-style PV: compute a fresh tile, store to pv, then update acc.
        {
            const int r0=(warp/2)*16,colbase=(warp%2)*(FA26_D/2);
            for(int col=colbase;col<colbase+FA26_D/2;col+=16){
                wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major>a;
                wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::row_major>b;
                wmma::fragment<wmma::accumulator,16,16,16,float>c;
                wmma::fill_fragment(c,0.f);
                for(int k=0;k<FA26_B;k+=16){
                    wmma::load_matrix_sync(a,ph+r0*FA26_PS+k,FA26_PS);
                    wmma::load_matrix_sync(b,vh[cur]+k*FA26_D+col,FA26_D);
                    wmma::mma_sync(c,a,b,c);
                }
                wmma::store_matrix_sync(pv+r0*FA26_D+col,c,FA26_D,wmma::mem_row_major);
            }
        }
        __syncthreads();
        for(int x=tid;x<FA26_B*FA26_D;x+=FA26_THREADS){
            const int r=x/FA26_D;
            acc[x]=acc[x]*alpha[r]+pv[x];
        }
        __syncthreads();
    }
    for(int x=tid;x<FA26_B*FA26_D;x+=FA26_THREADS)
        O[qb*FA26_D+x]=acc[x]/row_l[x/FA26_D];
}

template<int D>
static cudaError_t dispatch(const half* Q,const half* K,const half* V,float* O,int B,int H,int N) {
    constexpr size_t bytes=sizeof(Shared27<D>);
    static bool configured=false;
    if(bytes>48*1024 && !configured) { auto e=cudaFuncSetAttribute(flashattention_v27_tensor<D>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes); if(e!=cudaSuccess)return e; configured=true; }
    flashattention_v27_tensor<D><<<dim3(N/(32),H,B),128,bytes>>>(Q,K,V,O,N);
    return cudaGetLastError();
}
cudaError_t run_v27(const half* Q,const half* K,const half* V,float* O,int B,int H,int N,int d,int w) {
    if(B<=0||H<=0||N<=0||N%64) return cudaErrorInvalidValue;
    switch(d){
    case 32: return dispatch<32>(Q,K,V,O,B,H,N);
    case 64: return dispatch<64>(Q,K,V,O,B,H,N);
    case 128: return dispatch<128>(Q,K,V,O,B,H,N);
    default:return cudaErrorInvalidValue;
    }
}
