#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <math.h>
using namespace nvcuda;
//每行由4个lane负责,用workspace复用score和pv
// V16: V13 computation mapping; scores and pv share one FP32 workspace.
// Fixed non-causal attention N=4096, D=64; FP32 IO, FP16 MMA inputs,
// FP32 accumulation and online softmax state.
constexpr int FA16_N=4096, FA16_D=64, FA16_B=32, FA16_THREADS=128;
__global__ void flashattention_v16_tensor(const float* __restrict__ Q,
                                           const float* __restrict__ K,
                                           const float* __restrict__ V,
                                           float* __restrict__ O) {
    const int tid=threadIdx.x, warp=tid>>5;
    const int qb=blockIdx.x*FA16_B;
    __shared__ __align__(32) half qh[FA16_B*FA16_D];
    __shared__ __align__(32) half kh[FA16_D*FA16_B]; // K transposed: [D][B]
    __shared__ __align__(32) half vh[FA16_B*FA16_D];
    __shared__ __align__(32) half ph[FA16_B*FA16_B];
    // V16: reuse one 32x64 FP32 workspace for two non-overlapping lifetimes.
    // QK scores use workspace[0 : 32*32].
    // After Softmax has consumed all scores, PV uses workspace[0 : 32*64].
    __shared__ __align__(32) float workspace[FA16_B*FA16_D];
    float* const scores = workspace;
    float* const pv = workspace;
    __shared__ float acc[FA16_B*FA16_D];
    __shared__ float row_m[FA16_B], row_l[FA16_B];
    __shared__ float alpha[FA16_B];

    for(int x=tid;x<FA16_B*FA16_D;x+=FA16_THREADS){
        qh[x]=__float2half_rn(Q[qb*FA16_D+x]);
        acc[x]=0.f;
    }
    if(tid<FA16_B){row_m[tid]=-INFINITY;row_l[tid]=0.f;}
    __syncthreads();

    for(int kb=0;kb<FA16_N;kb+=FA16_B){
        for(int x=tid;x<FA16_B*FA16_D;x+=FA16_THREADS){
            const int j=x/FA16_D, d=x%FA16_D;
            kh[d*FA16_B+j]=__float2half_rn(K[(kb+j)*FA16_D+d]);
            vh[x]=__float2half_rn(V[(kb+j)*FA16_D+d]);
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
            for(int d=0;d<FA16_D;d+=16){
                wmma::load_matrix_sync(a,qh+r0*FA16_D+d,FA16_D);
                wmma::load_matrix_sync(b,kh+d*FA16_B+c0,FA16_B);
                wmma::mma_sync(c,a,b,c);
            }
            wmma::store_matrix_sync(scores+r0*FA16_B+c0,c,FA16_B,wmma::mem_row_major);
        }
        __syncthreads();
        // All QK stores to workspace are complete before Softmax reads scores.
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
            for(int j = c_base; j < FA16_B; j += 4) {
                local_max = fmaxf(local_max, scores[r * FA16_B + j] * 0.125f);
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
            for(int j = c_base; j < FA16_B; j += 4) {
                const float p = expf(scores[r * FA16_B + j] * 0.125f - nm);
                ph[r * FA16_B + j] = __float2half_rn(p);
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
            const int r0=(warp/2)*16, colbase=(warp%2)*32;
            for(int col=colbase;col<colbase+32;col+=16){
                wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> a;
                wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::row_major> b;
                wmma::fragment<wmma::accumulator,16,16,16,float> c;
                wmma::fill_fragment(c,0.f);
                for(int k=0;k<FA16_B;k+=16){
                    wmma::load_matrix_sync(a,ph+r0*FA16_B+k,FA16_B);
                    wmma::load_matrix_sync(b,vh+k*FA16_D+col,FA16_D);
                    wmma::mma_sync(c,a,b,c);
                }
                wmma::store_matrix_sync(pv+r0*FA16_D+col,c,FA16_D,wmma::mem_row_major);
            }
        }
        __syncthreads();
        // All PV stores are complete before threads read pv for acc update.
        for(int x=tid;x<FA16_B*FA16_D;x+=FA16_THREADS){
            const int r=x/FA16_D;
            acc[x]=acc[x]*alpha[r]+pv[x];
        }
        __syncthreads();
    }
    for(int x=tid;x<FA16_B*FA16_D;x+=FA16_THREADS)
        O[qb*FA16_D+x]=acc[x]/row_l[x/FA16_D];
}
