#include <cuda_runtime.h>
#include <math.h>
//一个CTA负责4个Q
constexpr int N = 4096;
constexpr int D = 64;
constexpr int BC = 64;
constexpr int THREADS = 128;
constexpr int BQ = 4;
// K Tile 每行增加 4 个 float，保持 16B 对齐并缓解跨行 Bank Conflict
constexpr int K_STRIDE = D + 4;

// 两级 Warp Reduce Max
__device__ __forceinline__
float blockReduceMax(float val, float* smem, int tid) {
    constexpr unsigned MASK = 0xffffffffu;
    const int lane_id = tid & 31;
    const int warp_id = tid >> 5;
    const int num_warps = blockDim.x >> 5;
    for (int s = 16; s > 0; s >>= 1) {
        val = fmaxf(val, __shfl_down_sync(MASK, val, s));
    }
    if (lane_id == 0)
        smem[warp_id] = val;
    __syncthreads();

    if (warp_id == 0) {
        float v = (lane_id < num_warps)
                ? smem[lane_id]
                : -INFINITY;
        for (int s = 16; s > 0; s >>= 1) {
            v = fmaxf(v, __shfl_down_sync(MASK, v, s));
        }
        if (lane_id == 0)
            smem[0] = v;
    }
    __syncthreads();
    return smem[0];
}

// 两级 Warp Reduce Sum
__device__ __forceinline__
float blockReduceSum(float val, float* smem, int tid) {
    constexpr unsigned MASK = 0xffffffffu;
    const int lane_id = tid & 31;
    const int warp_id = tid >> 5;
    const int num_warps = blockDim.x >> 5;

    for (int s = 16; s > 0; s >>= 1) {
        val += __shfl_down_sync(MASK, val, s);
    }
    if (lane_id == 0)
        smem[warp_id] = val;
    __syncthreads();

    if (warp_id == 0) {
        float v = (lane_id < num_warps)? smem[lane_id]: 0.0f;
        for (int s = 16; s > 0; s >>= 1) {
            v += __shfl_down_sync(MASK, v, s);
        }
        if (lane_id == 0)
            smem[0] = v;
    }
    __syncthreads();
    return smem[0];
}

// 16 Bytes GMEM -> SMEM
// 此版本针对 SM80+，例如 RTX 3090（SM86）
__device__ __forceinline__
void cp_async_16(void* smem, const void* gmem) {
    unsigned int shared_addr =
        static_cast<unsigned int>(
            __cvta_generic_to_shared(smem)
        );

    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 16;"
        ::
        "r"(shared_addr), "l"(gmem)
        : "memory"
    );
}

// V3：一个 CTA 负责 4 个 Query，K/V 单缓冲
__global__ void flashattention_v6(const float* Q,const float* K,const float* V,float* O) {
    const int tid = threadIdx.x;
    const int q_base = blockIdx.x * BQ;

    // Shared Memory
    __shared__ float Q_tile[BQ][D];
    __shared__ float K_tile[BC * K_STRIDE];
    __shared__ float V_tile[BC * D];
    __shared__ float smem_weight[BC];
    __shared__ float smem[32];

    // 1. 协作加载 4 个 Query
    for (int i = tid; i < BQ * D; i += THREADS) {
        Q_tile[i / D][i % D] =Q[(q_base + i / D) * D + i % D];
    }

    __syncthreads();
    // 2. Online Softmax 状态
    float m[BQ], l[BQ], o[BQ];
    #pragma unroll
    for (int q = 0; q < BQ; q++) {
        m[q] = -INFINITY;
        l[q] = 0.0f;
        o[q] = 0.0f;
    }
    constexpr int NUM_BLOCKS = N / BC;
    // 3. 遍历所有 K/V Tile
    for (int block = 0; block < NUM_BLOCKS; block++) {
        // 4. 协作加载 K Tile
        for (int i = tid * 4; i < BC * D;
             i += 4 * THREADS) {
            int row = i / D;
            int col = i % D;
            cp_async_16(
                &K_tile[row * K_STRIDE + col],
                &K[(block * BC + row) * D + col]
            );
        }
        // 5. 协作加载 V Tile
        for (int i = tid * 4; i < BC * D;
             i += 4 * THREADS) {
            int row = i / D;
            int col = i % D;
            cp_async_16(
                &V_tile[i],
                &V[(block * BC + row) * D + col]
            );
        }
        // 等待当前 Tile 的异步加载完成
        asm volatile("cp.async.commit_group;" ::: "memory");
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        // 6. 当前 K/V Tile 服务 4 个 Query
        for (int q = 0; q < BQ; q++) {
            // 计算 Score
            float score = -INFINITY;
            if (tid < BC) {
                score = 0.0f;
                for (int i = 0; i < D; i++) {
                    score +=
                        Q_tile[q][i] *
                        K_tile[tid * K_STRIDE + i];
                }
                score *= rsqrtf(static_cast<float>(D));
            }
            // 7. 当前 Tile 最大值
            float block_max =blockReduceMax(score, smem, tid);
            // 8. Online Softmax
            float max_new = fmaxf(m[q], block_max);
            float alpha = expf(m[q] - max_new);
            m[q] = max_new;
            float w = (tid < BC) ? expf(score - m[q]) : 0.0f;
            if (tid < BC) {
                smem_weight[tid] = w;
            }
            __syncthreads();
            // 9. 输出累加
            float o_t = 0.0f;
            if (tid < D) {
                for (int i = 0; i < BC; i++) {
                    o_t +=smem_weight[i] *V_tile[i * D + tid];
                }
            }
            o[q] = alpha * o[q] + o_t;
            // 10. 当前 Tile 权重求和
            // 内部第一次 __syncthreads() 保证
            // 所有线程完成 smem_weight 读取
            float blocksum =blockReduceSum(w, smem, tid);
            l[q] = alpha * l[q] + blocksum;
        }
        // 当前 K/V Tile 使用完毕
        // 下一轮才允许覆盖
        __syncthreads();
    }
    // 11. 最终归一化并写回
    if (tid < D) {
        for (int q = 0; q < BQ; q++) {
            O[(q_base + q) * D + tid] = o[q] / l[q];
        }
    }
}
