#include <ATen/ATen.h>
#include "flash_launch.h"
#include <cstdint>
#include <ATen/cuda/CUDAContext.h> //获取当前CUDA stream
#include <c10/cuda/CUDAGuard.h>    //管理当前CUDADevice
#include <c10/cuda/CUDAException.h>
#include <limits>
//Host wrapper
at::Tensor flash_forward(
    at::Tensor q,
    at::Tensor k,
    at::Tensor v,
    int64_t warps
) {
    // 1. 输入参数检查
    TORCH_CHECK(q.is_cuda()&&k.is_cuda()&&v.is_cuda(),"Q, K, V must be CUDA tensors");
    TORCH_CHECK(q.device()==k.device()&&q.device()==v.device(),
               "Q, K, V must be on the same device");
    TORCH_CHECK(q.scalar_type()==at::kHalf&&
                k.scalar_type()==at::kHalf&&
                v.scalar_type()==at::kHalf,
                 "Q, K, V must be FP16");
    TORCH_CHECK(q.dim() == 4 &&
                k.dim() == 4 &&
                v.dim() == 4,
                "Q, K, V must be 4D tensors");
    TORCH_CHECK(q.sizes() == k.sizes() &&
                q.sizes() == v.sizes(),
                "Q, K, V must have the same shape");
    
    int64_t B = q.size(0);
    int64_t H = q.size(1);
    int64_t N = q.size(2);
    int64_t D = q.size(3);
    TORCH_CHECK(
    B <= std::numeric_limits<int>::max() &&
    H <= std::numeric_limits<int>::max() &&
    N <= std::numeric_limits<int>::max(),
    "Tensor dimensions exceed int range");
    TORCH_CHECK(B > 0 && H > 0 && N > 0 && N % 64 == 0,
    "B and H must be positive, N must be a positive multiple of 64");
    TORCH_CHECK(
    D == 32 || D == 64 || D == 128,
    "Head dimension must be 32, 64 or 128");

    TORCH_CHECK(
        warps == 2 || warps == 4,
        "warps must be 2 or 4");
    
    TORCH_CHECK(q.is_contiguous() &&
                k.is_contiguous() &&
                v.is_contiguous(),
                "Q, K, V must be contiguous");            
    TORCH_CHECK(reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0 &&
                reinterpret_cast<uintptr_t>(k.data_ptr()) % 16 == 0 &&
                reinterpret_cast<uintptr_t>(v.data_ptr()) % 16 == 0,
                "Q, K, V must be 16-byte aligned");
    // 2. Device 与 Stream 管理
    c10::cuda::CUDAGuard guard(q.device());
    cudaStream_t stream=at::cuda::getCurrentCUDAStream();
    const auto* prop = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(
        N / (warps * 16) <= prop->maxGridSize[0] &&
        H <= prop->maxGridSize[1] &&
        B <= prop->maxGridSize[2],
        "Grid dimensions exceed device limits");
    TORCH_CHECK(
        N * D <= std::numeric_limits<int>::max(),
        "Per-head tensor size exceeds int indexing range");
    // 3. 输出 Tensor 分配
    at::Tensor o=at::empty(q.sizes(),q.options().dtype(at::kHalf));
    // 4. 获取数据指针:先获取pytorch的裸指针，再转换成CUDA的指针
    const half* Q=reinterpret_cast<const half*>(q.data_ptr<at::Half>());
    const half* K=reinterpret_cast<const half*>(k.data_ptr<at::Half>());
    const half* V=reinterpret_cast<const half*>(v.data_ptr<at::Half>());
    half* O =reinterpret_cast<half*>(o.data_ptr<at::Half>());
    // 5. 调用 run_v32 并返回结果
    cudaError_t err = run_v32(
    Q, K, V, O,
    static_cast<int>(B),
    static_cast<int>(H),
    static_cast<int>(N),
    static_cast<int>(D),
    static_cast<int>(warps),
    stream);
    C10_CUDA_CHECK(err);
    return o;
}