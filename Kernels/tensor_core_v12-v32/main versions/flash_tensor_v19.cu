#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <math.h>
using namespace nvcuda;
//每行由4个lane负责
// V19: V13 PV accumulation + V18 K layout.
// Fixed non-causal attention N=4096, D=64; FP32 IO, FP16 MMA inputs,
// FP32 accumulation and online softmax state.
constexpr int   FA19_B=32, FA19_THREADS=128;
template<int FA19_D> struct alignas(32) Shared19 {
    alignas(32) half qh[FA19_B*FA19_D];
    alignas(32) half kh[FA19_D*FA19_B]; // K row-major [B][D], interpreted as K^T col-major
    alignas(32) half vh[FA19_B*FA19_D];
    alignas(32) half ph[FA19_B*FA19_B];
    alignas(32) float scores[FA19_B*FA19_B];
    alignas(32) float pv[FA19_B*FA19_D];
    float acc[FA19_B*FA19_D];
    float row_m[FA19_B], row_l[FA19_B];
    float alpha[FA19_B];
};
template<int FA19_D>
__global__ void flashattention_v19_tensor(const float* __restrict__ Q,
                                           const float* __restrict__ K,
                                           const float* __restrict__ V,
                                           float* __restrict__ O, int N) {
    const size_t offset=(size_t(blockIdx.z)*gridDim.y+blockIdx.y)*N*FA19_D;
    Q+=offset; K+=offset; V+=offset; O+=offset;

    const int tid=threadIdx.x, warp=tid>>5;
    const int qb=blockIdx.x*FA19_B;
    extern __shared__ __align__(32) unsigned char storage[];
    auto& sm=*reinterpret_cast<Shared19<FA19_D>*>(storage);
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

    for(int x=tid;x<FA19_B*FA19_D;x+=FA19_THREADS){
        qh[x]=__float2half_rn(Q[qb*FA19_D+x]);
        acc[x]=0.f;
    }
    if(tid<FA19_B){row_m[tid]=-INFINITY;row_l[tid]=0.f;}
    __syncthreads();
    for(int kb=0;kb<N;kb+=FA19_B){
        for(int x=tid;x<FA19_B*FA19_D;x+=FA19_THREADS){
            kh[x]=__float2half_rn(K[kb*FA19_D+x]);
            vh[x]=__float2half_rn(V[kb*FA19_D+x]);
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
            for(int d=0;d<FA19_D;d+=16){
                wmma::load_matrix_sync(a,qh+r0*FA19_D+d,FA19_D);
                wmma::load_matrix_sync(b,kh+c0*FA19_D+d,FA19_D);
                wmma::mma_sync(c,a,b,c);
            }
            wmma::store_matrix_sync(scores+r0*FA19_B+c0,c,FA19_B,wmma::mem_row_major);
        }
        __syncthreads();
        // One thread per Q row; compute stable online softmax for this K tile.
                // ---- 并行 Softmax 阶段 ----
        // 映射策略：32 个 Query 行，分配给前 32 个线程（每个线程负责一行的一小部分？）
        // 更好的策略：Warp-per-Row。用 4 个 warp 处理 32 行，每个 warp 处理 8 行。
        // 或者：每行分配 4 个线程（128线程 / 32行 = 4线程/行），使用4路并行计算。
        // 这里的实现采用：1 个 warp 负责 8 行，每个 lane 负责8个元素。
        // 这样可以利用 __shfl_xor_sync 进行极速的 warp-level 规约。
        {
            // 假设 tid 从 0 到 127。
            // 每 32 个线程（1个warp）处理 8 行。例如 warp 0 处理 row 0-7。
            const int lane=tid&31;
            // 那么当前线程负责的行是：
            const int r = (warp * 8) + (lane / 4); 
            // 当前线程在一行 32 个元素中，负责的起始列（步长为 4，共负责 8 个元素）：
            const int c_base = lane % 4;
            // 1. 找该行的局部最大值 bm
            float local_max = -INFINITY;
            for(int j = c_base; j < FA19_B; j += 4) {
                local_max = fmaxf(local_max, scores[r * FA19_B + j] * rsqrtf(float(FA19_D)));
            }
            // 使用 Shuffle 在 4 个线程间规约最大值
            local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffff, local_max, 1));
            local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffff, local_max, 2));
            const float bm = local_max;
            // 2. 更新全局 m 和 alpha
            // 为了简单，只让每行的 0 号线程（c_base==0）去更新全局状态
            float nm, alpha_r;
            // 只有负责该行的 4 个线程里的 0 号线程去读 row_m 和写 next_m
            // 为了避免冲突，先同步一下（其实不需要，因为 row_m[r] 在上个循环结尾已同步）
            if(c_base == 0) {
                nm = fmaxf(row_m[r], bm);
                alpha[r] = expf(row_m[r] - nm);
                row_m[r]=nm; // 记录供后面 acc 更新使用
            }
            // 广播 alpha_r 和 nm 给同组的另外 3 个线程
            //alpha_r = __shfl_sync(0xffffffff, alpha_r, (lane / 4) * 4); // 取该组 0 号线程的值
            nm = __shfl_sync(0xffffffff, nm, (lane / 4) * 4);
            // 3. 计算 exp 并累加 sum，同时转成 half 存入 ph
            float local_sum = 0.f;
            for(int j = c_base; j < FA19_B; j += 4) {
                const float p = expf(scores[r * FA19_B + j] * rsqrtf(float(FA19_D)) - nm);
                ph[r * FA19_B + j] = __float2half_rn(p);
                local_sum += p;
            }
            // 规约 sum
            local_sum += __shfl_xor_sync(0xffffffff, local_sum, 1);
            local_sum += __shfl_xor_sync(0xffffffff, local_sum, 2);
            // 4. 更新 row_l
            if(c_base == 0) {
                row_l[r] = row_l[r] * alpha[r] + local_sum;
            }
        }
        __syncthreads();
        // PV: 4 warps own disjoint 16x32 output regions.
        // Each output 16x16 requires two MMA operations along K=32.
        {
            const int r0=(warp/2)*16, colbase=(warp%2)*(FA19_D/2);
            for(int col=colbase;col<colbase+FA19_D/2;col+=16){
                wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> a;
                wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::row_major> b;
                wmma::fragment<wmma::accumulator,16,16,16,float> c;
                wmma::fill_fragment(c,0.f);
                for(int k=0;k<FA19_B;k+=16){
                    wmma::load_matrix_sync(a,ph+r0*FA19_B+k,FA19_B);
                    wmma::load_matrix_sync(b,vh+k*FA19_D+col,FA19_D);
                    wmma::mma_sync(c,a,b,c);
                }
                wmma::store_matrix_sync(pv+r0*FA19_D+col,c,FA19_D,wmma::mem_row_major);
            }
        }
        __syncthreads();
        for(int x=tid;x<FA19_B*FA19_D;x+=FA19_THREADS){
            const int r=x/FA19_D;
            acc[x]=acc[x]*alpha[r]+pv[x];
        }
        __syncthreads();
    }
    for(int x=tid;x<FA19_B*FA19_D;x+=FA19_THREADS)
        O[qb*FA19_D+x]=acc[x]/row_l[x/FA19_D];
}

template<int D>
static cudaError_t dispatch(const float* Q,const float* K,const float* V,float* O,int B,int H,int N) {
    constexpr size_t bytes=sizeof(Shared19<D>);
    static bool configured=false;
    if(bytes>48*1024 && !configured) { auto e=cudaFuncSetAttribute(flashattention_v19_tensor<D>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes); if(e!=cudaSuccess)return e; configured=true; }
    flashattention_v19_tensor<D><<<dim3(N/(32),H,B),128,bytes>>>(Q,K,V,O,N);
    return cudaGetLastError();
}
cudaError_t run_v19(const float* Q,const float* K,const float* V,float* O,int B,int H,int N,int d,int w) {
    if(B<=0||H<=0||N<=0||N%64) return cudaErrorInvalidValue;
    switch(d){
    case 32: return dispatch<32>(Q,K,V,O,B,H,N);
    case 64: return dispatch<64>(Q,K,V,O,B,H,N);
    case 128: return dispatch<128>(Q,K,V,O,B,H,N);
    default:return cudaErrorInvalidValue;
    }
}
