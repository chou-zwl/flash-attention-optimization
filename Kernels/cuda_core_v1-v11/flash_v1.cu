#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <cmath>
#include <cstdlib>
#include <algorithm>
#include <random>
#include <iomanip>

#define CUDA_CHECK(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        std::cerr << "CUDA Error: " << cudaGetErrorString(err) \
                  << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
        std::exit(EXIT_FAILURE); \
    } \
} while (0)

constexpr int N = 4096;
constexpr int D = 64;
constexpr int BC = 128;
constexpr int THREADS = 128;
__device__ __forceinline__ float warpReduceMax(float temp){
    constexpr unsigned MASK=0xffffffffu;
    for(int s=16;s>0;s/=2){
        temp=fmaxf(temp,__shfl_down_sync(MASK,temp,s));
    }
    return temp;
}

__device__ __forceinline__
float warpReduceSum(float val) {
    constexpr unsigned MASK = 0xffffffffu;

    for (int s = 16; s > 0; s /= 2) {
        val += __shfl_down_sync(MASK, val, s);
    }
    return val;
}
// 一个 CUDA Block 负责一个 Query
__global__ void flashattention_v1(const float* Q,const float* K,const float* V,float* O) {
    int tid = threadIdx.x;
    // 1. 当前处理的 Query 索引
    int query_idx = blockIdx.x;
    // 2. Shared Memory
    __shared__ float Q_tile[D];
    __shared__ float smem_score[BC];
    __shared__ float smem_weight[BC];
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
        smem_score[tid]=score;
        __syncthreads();
        // TODO: 后续进行 Online Softmax 更新
        for (int stride = BC / 2; stride >= 32; stride >>= 1) {
            if(tid<stride)
             smem_score[tid]=fmaxf(smem_score[tid],smem_score[tid+stride]);
          __syncthreads();
        } 
        if (tid < 32) {
        float temp=smem_score[tid];
        temp = warpReduceMax(temp);
        if (tid == 0) {
           smem_score[0] = temp;
       }
      }
      __syncthreads();
        float block_max = smem_score[0];
        float max_new = fmaxf(m, block_max);
        float alpha = expf(m - max_new);
        m = max_new;
        smem_weight[tid]=expf(score-m);
        __syncthreads();
        float o_t=0.0f;
        if(tid<D){
            for(int i=0;i<BC;i++){
                int v_idx = (block * BC + i) * D + tid;
                o_t += smem_weight[i] * V[v_idx];
            }
        }
        o=alpha*o+o_t;
         __syncthreads();
        for (int stride = BC / 2; stride >=32; stride >>= 1) {
            if(tid<stride)
            smem_weight[tid]+=smem_weight[tid+stride];
            __syncthreads();
        } 
       if (tid < 32) {
       float temp = smem_weight[tid];
       temp = warpReduceSum(temp);
       if (tid == 0) {
           smem_weight[0] = temp;
       }
      }
      __syncthreads();
        l=alpha*l+smem_weight[0];
      __syncthreads();
      //
    }
    // 6. 最终归一化并写入 O
    if(tid<D)
    O[query_idx*D+tid]=o/l;
}

void attention_cpu(
    const float* Q,
    const float* K,
    const float* V,
    float* O
) {
    std::vector<float> scores(N);

    const float scale = 1.0f / std::sqrt(static_cast<float>(D));

    for (int q = 0; q < N; q++) {

        // 1. 计算当前 Query 对所有 Key 的 Score
        float max_score = -INFINITY;

        for (int j = 0; j < N; j++) {

            float score = 0.0f;

            for (int k = 0; k < D; k++) {
                score += Q[q * D + k] * K[j * D + k];
            }

            score *= scale;

            scores[j] = score;
            max_score = std::max(max_score, score);
        }

        // 2. Softmax
        float sum = 0.0f;

        for (int j = 0; j < N; j++) {
            scores[j] = std::exp(scores[j] - max_score);
            sum += scores[j];
        }

        // 3. 计算输出
        for (int d = 0; d < D; d++) {

            float output = 0.0f;

            for (int j = 0; j < N; j++) {
                output += scores[j] * V[j * D + d];
            }

            O[q * D + d] = output / sum;
        }
    }
}
bool check_result(
    const std::vector<float>& gpu,
    const std::vector<float>& cpu,
    float atol,
    float rtol
) {
    float max_abs_error = 0.0f;
    float max_rel_error = 0.0f;
    int error_count = 0;

    for (size_t i = 0; i < gpu.size(); i++) {

        if (!std::isfinite(gpu[i])) {
            error_count++;
            continue;
        }

        float abs_error = std::abs(gpu[i] - cpu[i]);

        float rel_error = abs_error /
            std::max(std::abs(cpu[i]), 1e-6f);

        max_abs_error = std::max(max_abs_error, abs_error);
        max_rel_error = std::max(max_rel_error, rel_error);

        if (abs_error > atol + rtol * std::abs(cpu[i])) {
            error_count++;
        }
    }

    std::cout << "\n========== Correctness Test ==========\n";
    std::cout << "Max absolute error: " << max_abs_error << "\n";
    std::cout << "Max relative error: " << max_rel_error << "\n";
    std::cout << "Error count: " << error_count
              << " / " << gpu.size() << "\n";

    if (error_count == 0) {
        std::cout << "Result: PASS\n";
        return true;
    }

    std::cout << "Result: FAIL\n";
    return false;
}

int main() {

    // 1. 基本参数
    constexpr int M = N;

    const size_t bytes =
        static_cast<size_t>(M) * D * sizeof(float);

    std::cout << "========== FlashAttention V1 ==========\n";
    std::cout << "Sequence Length: " << N << "\n";
    std::cout << "Head Dimension: " << D << "\n";
    std::cout << "Query Block Size: 1\n";
    std::cout << "KV Block Size: " << BC << "\n";
    std::cout << "Threads per Block: " << THREADS << "\n";
    std::cout << "Grid Size: " << M << "\n";

    // 2. Host 内存
    std::vector<float> h_Q(M * D);
    std::vector<float> h_K(M * D);
    std::vector<float> h_V(M * D);
    std::vector<float> h_O(M * D);
    std::vector<float> h_O_ref(M * D);

    // 3. 初始化数据
    std::mt19937 gen(12345);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    for (int i = 0; i < M * D; i++) {
        h_Q[i] = dist(gen);
        h_K[i] = dist(gen);
        h_V[i] = dist(gen);
    }

    // 4. Device 内存
    float *d_Q = nullptr;
    float *d_K = nullptr;
    float *d_V = nullptr;
    float *d_O = nullptr;

    CUDA_CHECK(cudaMalloc((void**)&d_Q, bytes));
    CUDA_CHECK(cudaMalloc((void**)&d_K, bytes));
    CUDA_CHECK(cudaMalloc((void**)&d_V, bytes));
    CUDA_CHECK(cudaMalloc((void**)&d_O, bytes));

    // 5. Host -> Device
    CUDA_CHECK(cudaMemcpy(
        d_Q, h_Q.data(), bytes, cudaMemcpyHostToDevice
    ));

    CUDA_CHECK(cudaMemcpy(
        d_K, h_K.data(), bytes, cudaMemcpyHostToDevice
    ));

    CUDA_CHECK(cudaMemcpy(
        d_V, h_V.data(), bytes, cudaMemcpyHostToDevice
    ));

    // 6. Kernel Launch
    dim3 grid(M);
    dim3 block(THREADS);

    std::cout << "\nLaunching FlashAttention V1...\n";

    flashattention_v1<<<grid, block>>>(
        d_Q, d_K, d_V, d_O
    );

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // 7. Device -> Host
    CUDA_CHECK(cudaMemcpy(
        h_O.data(), d_O, bytes, cudaMemcpyDeviceToHost
    ));

    std::cout << "GPU Kernel Finished.\n";

    // 8. CPU Reference
    std::cout << "\nRunning CPU Reference...\n";

    attention_cpu(
        h_Q.data(),
        h_K.data(),
        h_V.data(),
        h_O_ref.data()
    );

    std::cout << "CPU Reference Finished.\n";

    // 9. Correctness Test
    bool passed = check_result(
        h_O,
        h_O_ref,
        1e-4f,
        1e-4f
    );

    // 10. Free GPU Memory
    CUDA_CHECK(cudaFree(d_Q));
    CUDA_CHECK(cudaFree(d_K));
    CUDA_CHECK(cudaFree(d_V));
    CUDA_CHECK(cudaFree(d_O));

    return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
