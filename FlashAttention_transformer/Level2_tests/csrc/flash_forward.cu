#include <ATen/ATen.h>
#include "flash_launch.h"
#include <cstdint>
#include <ATen/cuda/CUDAContext.h> //获取当前CUDA stream
#include <c10/cuda/CUDAGuard.h>    //管理当前CUDADevice
#include <c10/cuda/CUDAException.h>
#include <limits>
static void check_tensor_layout(
    const at::Tensor& x,
    const char* name
){
    // Head Dim 方向必须连续
    TORCH_CHECK(
        x.stride(3) == 1,
        name, ": last dimension stride must be 1"
    );
    // Tensor 首地址必须16B对齐
    TORCH_CHECK(
        reinterpret_cast<uintptr_t>(
            x.data_ptr()
        ) % 16 == 0,
        name, ": data pointer must be 16-byte aligned"
    );
    // 检查 Batch、Head、Token 方向的 Stride
    for(int i = 0; i < 3; ++i){
        TORCH_CHECK(
            x.stride(i) >= 0,
            name, ": negative strides are unsupported"
        );
        if(x.size(i) > 1){
            TORCH_CHECK(
                x.stride(i) % 8 == 0,
                name, ": stride must be a multiple of 8 "
                      "FP16 elements in dimension ", i
            );
        }
    }
}
//Host wrapper
at::Tensor flash_forward(
    at::Tensor q,
    at::Tensor k,
    at::Tensor v,
    int64_t warps,
    bool causal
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

    // K 和 V 的形状必须一致
    TORCH_CHECK(
        k.sizes() == v.sizes(),
        "K and V must have the same shape");
        // Q 和 K 的 Batch、序列长度、Head Dim 必须一致
        TORCH_CHECK(
            q.size(0) == k.size(0) &&
            q.size(2) == k.size(2) &&
            q.size(3) == k.size(3),
            "Q and K must have the same B, N and D"
        );
    // 获取 Tensor 维度
    int64_t B   = q.size(0);
    int64_t Hq  = q.size(1);
    int64_t Hkv = k.size(1);
    int64_t N   = q.size(2);
    int64_t D   = q.size(3);

    // 检查 int 类型范围
    TORCH_CHECK(
        B   <= std::numeric_limits<int>::max() &&
        Hq  <= std::numeric_limits<int>::max() &&
        Hkv <= std::numeric_limits<int>::max() &&
        N   <= std::numeric_limits<int>::max(),
        "Tensor dimensions exceed int range"
    );
    // 检查维度合法性
    TORCH_CHECK(
        B > 0 &&
        Hq > 0 &&
        Hkv > 0 &&
        N > 0,
        "B, Hq, Hkv must be positive"
    );
    // 检查 GQA 分组是否合法
    TORCH_CHECK(
        Hq % Hkv == 0,
        "Hq must be divisible by Hkv"
    );
    TORCH_CHECK(
    D == 32 || D == 64 || D == 128,
    "Head dimension must be 32, 64 or 128");

    TORCH_CHECK(
        warps == 2 || warps == 4,
        "warps must be 2 or 4");
    
    check_tensor_layout(q, "Q");
    check_tensor_layout(k, "K");
    check_tensor_layout(v, "V");
    // 2. Device 与 Stream 管理
    c10::cuda::CUDAGuard guard(q.device());
    cudaStream_t stream=at::cuda::getCurrentCUDAStream();
    const auto* prop = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(
    (N-1) /(warps*16)+1 <= prop->maxGridSize[0] &&
    Hq <= prop->maxGridSize[1] &&
    B <= prop->maxGridSize[2],
    "Grid dimensions exceed device limits");
    TORCH_CHECK(
        N * D <= std::numeric_limits<int>::max(),
        "Per-head tensor size exceeds int indexing range");
    // 3. 输出 Tensor 分配
    at::Tensor o = at::empty({B, N, Hq, D},q.options().dtype(at::kHalf));
    // 4. 获取数据指针:先获取pytorch的裸指针，再转换成CUDA的指针
    const half* Q=reinterpret_cast<const half*>(q.data_ptr<at::Half>());
    const half* K=reinterpret_cast<const half*>(k.data_ptr<at::Half>());
    const half* V=reinterpret_cast<const half*>(v.data_ptr<at::Half>());
    half* O =reinterpret_cast<half*>(o.data_ptr<at::Half>());
    TensorStride qs{
        q.stride(0),
        q.stride(1),
        q.stride(2)};
    TensorStride ks{
        k.stride(0),
        k.stride(1),
        k.stride(2)};
    TensorStride vs{
        v.stride(0),
        v.stride(1),
        v.stride(2)};
    // 5. 调用 run_v32 并返回结果
    cudaError_t err = run_v32(
    Q, K, V, O,
    static_cast<int>(B),
    static_cast<int>(Hq),
    static_cast<int>(Hkv),
    static_cast<int>(N),
    static_cast<int>(D),
    static_cast<int>(warps),
    qs,ks,vs,
    causal,
    stream);
    C10_CUDA_CHECK(err);
    return o;
}