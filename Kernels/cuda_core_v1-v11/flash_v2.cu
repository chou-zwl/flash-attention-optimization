#include <cuda_runtime.h>
#include <math.h>
//两级warp归约
constexpr int N = 4096;
constexpr int D = 64;
constexpr int BC = 128;
constexpr int THREADS = 128;
__device__ __forceinline__ float blockReduceMax(float val,float* smem,int tid){
    constexpr unsigned MASK=0xffffffffu;
    const int lane_id = tid & 31;
    const int warp_id = tid >> 5;
    const int num_warps = blockDim.x >> 5;
    //每个warp内部先归约
    for(int s=16;s>0;s>>=1){
        val=fmaxf(val,__shfl_down_sync(MASK,val,s));
    }
    if(lane_id==0) smem[warp_id]=val;
    __syncthreads();
    if(warp_id==0){
        float v=(lane_id<num_warps) ? smem[lane_id]:-INFINITY;
        for(int s=16;s>0;s>>=1){
            v = fmaxf(v, __shfl_down_sync(MASK, v, s));
        }
        if(lane_id==0) smem[0]=v;
    }
    __syncthreads();
    return smem[0];
}
__device__ __forceinline__ float blockReduceSum(float val, float* smem, int tid) {
    constexpr unsigned MASK = 0xffffffffu;
    const int lane_id = tid & 31;
    const int warp_id = tid >> 5;
    const int num_warps = blockDim.x >> 5;

    for (int s = 16; s > 0; s >>= 1)
        val += __shfl_down_sync(MASK, val, s);

    if (lane_id == 0) smem[warp_id] = val;
    __syncthreads();

    if (warp_id == 0) {
        float v = (lane_id < num_warps) ? smem[lane_id] : 0.0f;
        for (int s = 16; s > 0; s >>= 1)
            v += __shfl_down_sync(MASK, v, s);
        if (lane_id == 0) smem[0] = v;
    }
    __syncthreads();

    return smem[0];
}
// 一个 CUDA Block 负责一个 Query
__global__ void flashattention_v2(const float* Q,const float* K,const float* V,float* O) {
    int tid = threadIdx.x;
    // 1. 当前处理的 Query 索引
    int query_idx = blockIdx.x;
    // 2. Shared Memory
    __shared__ float Q_tile[D];
   // __shared__ float smem_score[BC];
    __shared__ float smem_weight[BC];
    __shared__ float smem[32];
    // __shared__ float smem_o[D];
   // __shared__ float max=-INFINITY;
    if(tid<D) Q_tile[tid]=Q[query_idx*D+tid];
        __syncthreads();
    // 3. 初始化 Online Softmax 状态
    float m=-INFINITY;
    float l = 0;
    float o=0;
    // 4. 计算总共需要处理多少个 K/V Block
    constexpr int NUM_BLOCKS = N / BC;
    // 5. 循环处理 K/V Block
    for (int block = 0; block < NUM_BLOCKS; block++) {
        int kv_idx = block * BC + tid;
        // TODO: 加载当前 Query
        //float query=Q[query_idx*D+tid];
        // TODO: 计算当前线程负责的 Score
        float score=0.0f;
        for(int i=0;i<D;i++){
         score+=Q_tile[i]*K[kv_idx*D+i];
        }
        score *= rsqrtf(static_cast<float>(D));
        // TODO: 写入 smem_score
        //smem_score[tid]=score;
       // __syncthreads();
        // TODO: 后续进行 Online Softmax 更新
        float block_max = blockReduceMax(score,smem,tid);
        float max_new = fmaxf(m, block_max);
        float alpha = expf(m - max_new);
        m = max_new;
        float w = expf(score - m);
        smem_weight[tid] = w;
        __syncthreads();
        float o_t=0.0f;
        if(tid<D){
            for(int i=0;i<BC;i++){
                int v_idx = (block * BC + i) * D + tid;
                o_t += smem_weight[i] * V[v_idx];
            }
        }
        o=alpha*o+o_t;
         //__syncthreads();
        float blocksum=blockReduceSum(w,smem,tid);
        l=alpha*l+blocksum;
    }
    // 6. 最终归一化并写入 O
    if(tid<D)
    O[query_idx*D+tid]=o/l;
}