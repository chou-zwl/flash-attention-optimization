//调整线程组织方式
#include <cuda_runtime.h>
#include <math.h>

constexpr int N = 4096;
constexpr int D = 64;
constexpr int BC = 64;
constexpr int THREADS = 128;
constexpr int BQ = 4;
constexpr unsigned FULL_MASK = 0xffffffffu;

// Warp 内最大值归约，并广播给全部 32 个 Lane
__device__ __forceinline__
float warpReduceMax(float val) {
    for (int s = 16; s > 0; s >>= 1) {
        val = fmaxf(
            val,
            __shfl_down_sync(FULL_MASK, val, s)
        );
    }
    return __shfl_sync(FULL_MASK, val, 0);
}
// Warp 内求和归约，并广播给全部 32 个 Lane
__device__ __forceinline__
float warpReduceSum(float val) {
    for (int s = 16; s > 0; s >>= 1) {
        val += __shfl_down_sync(FULL_MASK, val, s);
    }
    return __shfl_sync(FULL_MASK, val, 0);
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
// 发起一个 K/V Tile 的异步搬运
// 每个 CTA 的 128 个线程共同加载
__device__ __forceinline__
void load_kv_tile(float* K_smem,float* V_smem,const float* K,const float* V,int block,int tid) {
    for (int i = tid * 4;
         i < BC * D;
         i += 4 * THREADS) {
        int row = i / D;
        int col = i % D;
        cp_async_16(
            &K_smem[i],
            &K[(block * BC + row) * D + col]
        );
    }
    for (int i = tid * 4;
         i < BC * D;
         i += 4 * THREADS) {
        int row = i / D;
        int col = i % D;
        cp_async_16(
            &V_smem[i],
            &V[(block * BC + row) * D + col]
        );
    }
    asm volatile(
        "cp.async.commit_group;"
        ::: "memory"
    );
}

__global__ void flashattention_v5(const float* Q,const float* K,const float* V,float* O) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    // 一个 Warp 负责一个 Query
    const int q = blockIdx.x * BQ + warp_id;
    // 每个 Lane 负责两个 Key
    const int key0 = lane_id;
    const int key1 = lane_id + 32;
    // 每个 Lane 负责两个输出特征
    const int d0 = lane_id;
    const int d1 = lane_id + 32;
    // 每个 Warp 的 32 个线程共享同一个 Query
    // 每个 Lane 加载两个 Q 元素到寄存器
    const float q0 = Q[q * D + d0];
    const float q1 = Q[q * D + d1];
    // 动态 Shared Memory：K/V Double Buffer
    // Host 端需要申请 64 KiB
    extern __shared__ __align__(16) float shared_mem[];
    float* K_tile[2] = {
        shared_mem,
        shared_mem + BC * D
    };
    float* V_tile[2] = {
        shared_mem + 2 * BC * D,
        shared_mem + 3 * BC * D
    };
    // 每个 Lane 维护自己的 Online Softmax 状态
    // m、l 在同一个 Warp 内保持一致
    float m = -INFINITY;
    float l = 0.0f;
    // 两个输出特征的未归一化累加值
    float o0 = 0.0f;
    float o1 = 0.0f;
    constexpr float SCALE = 0.125f; // 1 / sqrt(64)
    constexpr int NUM_BLOCKS = N / BC;
    // 预加载 Tile 0 到 Buffer 0
    load_kv_tile(K_tile[0],V_tile[0],K,V,0,tid);

    for (int block = 0; block < NUM_BLOCKS; block++) {
        const int curr = block & 1;
        const int next = curr ^ 1;
        // 等待当前 K/V Tile 加载完成
        asm volatile(
            "cp.async.wait_group 0;"
            ::: "memory"
        );
        // 所有线程确认当前 Tile 可读取
        __syncthreads();
        // 提前加载下一个 Tile 到另一块 Buffer
        if (block + 1 < NUM_BLOCKS) {
            load_kv_tile(K_tile[next],V_tile[next],K,V,block + 1,tid);
        }
        // =====================================
        // 1. QK：每个 Warp 处理一个 Query
        // =====================================
        float score0 = 0.0f;
        float score1 = 0.0f;
        // 一个 Lane 负责两个 Key 的完整 64 维点积
        for (int d = 0; d < D; d++) {
            // 广播本 Warp 中持有 Q[d] 的 Lane
            float q_val;
            if (d < 32) {
                q_val = __shfl_sync(
                    FULL_MASK, q0, d
                );
            } else {
                q_val = __shfl_sync(
                    FULL_MASK, q1, d - 32
                );
            }
            score0 +=
                q_val * K_tile[curr][key0 * D + d];
            score1 +=
                q_val * K_tile[curr][key1 * D + d];
        }
        score0 *= SCALE;
        score1 *= SCALE;
        // =====================================
        // 2. Warp Max Reduce
        // =====================================
        float local_max = fmaxf(score0, score1);
        float block_max = warpReduceMax(local_max);
        // Online Softmax 更新
        float max_new = fmaxf(m, block_max);
        float alpha = expf(m - max_new);
        m = max_new;
        float w0 = expf(score0 - m);
        float w1 = expf(score1 - m);
        // =====================================
        // 3. Warp Sum Reduce
        // =====================================
        float local_sum = w0 + w1;
        float block_sum = warpReduceSum(local_sum);
        l = alpha * l + block_sum;
        // =====================================
        // 4. PV：每个 Warp 处理一个 Query
        // =====================================
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        // Key 0~31
        for (int j = 0; j < 32; j++) {
            // 从 Lane j 广播该 Key 的 Softmax 权重
            float w = __shfl_sync(FULL_MASK, w0, j);
            acc0 +=
                w * V_tile[curr][j * D + d0];
            acc1 +=
                w * V_tile[curr][j * D + d1];
        }
        // Key 32~63
        for (int j = 0; j < 32; j++) {
            float w = __shfl_sync(
                FULL_MASK, w1, j
            );
            const int key = j + 32;
            acc0 +=w * V_tile[curr][key * D + d0];
            acc1 +=w * V_tile[curr][key * D + d1];
        }
        // Online Softmax 输出累加
        o0 = alpha * o0 + acc0;
        o1 = alpha * o1 + acc1;
        // 当前 Buffer 的读取已经完成
        // 所有 Warp 必须完成后才能进入下一轮
        __syncthreads();
    }
    O[q * D + d0] = o0 / l;
    O[q * D + d1] = o1 / l;
}
