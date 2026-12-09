//double buffer
#include <cuda_runtime.h>
#include <math.h>

constexpr int N = 4096;
constexpr int D = 64;
constexpr int BC = 64;
constexpr int THREADS = 128;
constexpr int BQ = 4;

__device__ __forceinline__
float blockReduceMax(float val, float* smem, int tid) {
    constexpr unsigned MASK = 0xffffffffu;
    const int lane_id = tid & 31;
    const int warp_id = tid >> 5;
    const int num_warps = blockDim.x >> 5;
    for (int s = 16; s > 0; s >>= 1) {
        val = fmaxf(val, __shfl_down_sync(MASK, val, s));
    }
    if (lane_id == 0) {
        smem[warp_id] = val;
    }
    __syncthreads();

    if (warp_id == 0) {
        float v = (lane_id < num_warps)
                ? smem[lane_id]
                : -INFINITY;

        for (int s = 16; s > 0; s >>= 1) {
            v = fmaxf(v, __shfl_down_sync(MASK, v, s));
        }

        if (lane_id == 0) {
            smem[0] = v;
        }
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__
float blockReduceSum(float val, float* smem, int tid) {
    constexpr unsigned MASK = 0xffffffffu;

    const int lane_id = tid & 31;
    const int warp_id = tid >> 5;
    const int num_warps = blockDim.x >> 5;

    for (int s = 16; s > 0; s >>= 1) {
        val += __shfl_down_sync(MASK, val, s);
    }

    if (lane_id == 0) {
        smem[warp_id] = val;
    }
    __syncthreads();

    if (warp_id == 0) {
        float v = (lane_id < num_warps)
                ? smem[lane_id]
                : 0.0f;
        for (int s = 16; s > 0; s >>= 1) {
            v += __shfl_down_sync(MASK, v, s);
        }

        if (lane_id == 0) {
            smem[0] = v;
        }
    }
    __syncthreads();

    return smem[0];
}

// 16 Bytes GMEM -> SMEM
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

// 只负责发起一个 K/V Tile 的异步搬运
__device__ __forceinline__
void load_kv_tile(float* K_smem,float* V_smem,const float* K,const float* V,int block,int tid) {
    for (int i = tid * 4; i < BC * D; i += 4 * THREADS) {
        int row = i / D;
        int col = i % D;
        cp_async_16(
            &K_smem[i],
            &K[(block * BC + row) * D + col]
        );
    }
    for (int i = tid * 4; i < BC * D; i += 4 * THREADS) {
        int row = i / D;
        int col = i % D;
        cp_async_16(
            &V_smem[i],
            &V[(block * BC + row) * D + col]
        );
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

__global__ void flashattention_v4(const float* Q, const float* K, const float* V, float* O) {
    const int tid = threadIdx.x;
    const int q_base = blockIdx.x * BQ;
    // Double Buffer
    __shared__ float Q_tile[BQ][D];
    __shared__ float smem_weight[BC];
    __shared__ float smem[32];
    // 动态 Shared Memory，存放 K/V 双缓冲
    extern __shared__ float shared_mem[];
    
    float* K_tile[2] = {
        shared_mem,
        shared_mem + BC * D
    };
    
    float* V_tile[2] = {
        shared_mem + 2 * BC * D,
        shared_mem + 3 * BC * D
    };

    // 加载 Q Tile
    for (int i = tid; i < BQ * D; i += THREADS) {
        Q_tile[i / D][i % D] =Q[(q_base + i / D) * D + i % D];
    }
    __syncthreads();
    // Online Softmax
    float m[BQ], l[BQ], o[BQ];
    #pragma unroll
    for (int q = 0; q < BQ; q++) {
        m[q] = -INFINITY;
        l[q] = 0.0f;
        o[q] = 0.0f;
    }
    constexpr int NUM_BLOCKS = N / BC;
    // 预加载第 0 个 K/V Tile 到 Buffer 0
    load_kv_tile( K_tile[0], V_tile[0], K, V, 0, tid);
    for (int block = 0; block < NUM_BLOCKS; block++) {
        int curr = block & 1;
        int next = curr ^ 1;
        // 等待当前 Tile 的 cp.async 完成
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();

        // 提前加载下一个 Tile
        if (block + 1 < NUM_BLOCKS) {
            load_kv_tile( K_tile[next], V_tile[next], K, V, block + 1, tid);
        }
        // 当前 Buffer 计算
        for (int q = 0; q < BQ; q++) {
            float score = -INFINITY;
            if (tid < BC) {
                score = 0.0f;
                for (int i = 0; i < D; i++) {
                    score +=Q_tile[q][i] *K_tile[curr][tid * D + i];
                }
                score *= rsqrtf(static_cast<float>(D));
            }
            float block_max =blockReduceMax(score, smem, tid);
            float max_new = fmaxf(m[q], block_max);
            float alpha = expf(m[q] - max_new);
            m[q] = max_new;
            float w = (tid < BC)? expf(score - m[q]): 0.0f;
            if (tid < BC) {
                smem_weight[tid] = w;
            }
            __syncthreads();
            float o_t = 0.0f;
            if (tid < D) {
                for (int i = 0; i < BC; i++) {
                    o_t +=smem_weight[i] *V_tile[curr][i * D + tid];
                }
            }
            o[q] = alpha * o[q] + o_t;
            float blocksum =blockReduceSum(w, smem, tid);
            l[q] = alpha * l[q] + blocksum;
        }
        // 当前 Buffer 的所有计算和读取已经结束
        // 下一轮才允许重新使用它
        __syncthreads();
    }
    if (tid < D) {
        for (int q = 0; q < BQ; q++) {
            O[(q_base + q) * D + tid] = o[q] / l[q];
        }
    }
}