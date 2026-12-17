//负责将PyTorch Tensor转换为底层CUDA Kernel所需要的指针、Shape、Stride和Stream。
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cmath>
#include <climits>
#include <mutex>
#include <unordered_set>
#include "decode_launch.h"
// 提取 Tensor 的实际 Stride
static TensorStride get_stride(
    const torch::Tensor& x
) {
    return TensorStride{
        x.stride(0),
        x.stride(1),
        x.stride(2)
    };
}
// 检查 Tensor 地址及 Stride 对齐
static void check_alignment(
    const torch::Tensor& x,
    int alignment,
    const char* name
) {
    uintptr_t ptr =
        reinterpret_cast<uintptr_t>(x.data_ptr());
    TORCH_CHECK(
        ptr % (alignment * sizeof(half)) == 0,
        name, " data pointer is not aligned"
    );
    for (int i = 0; i < 3; ++i) {
        if (x.size(i) > 1) {
            TORCH_CHECK(
                x.stride(i) >= 0 &&
                x.stride(i) % alignment == 0,
                name, " stride alignment error"
            );
        }
    }
}
// 每个 CUDA Device 只初始化一次
static void ensure_decode_initialized(
    int device
) {
    static std::mutex mutex;
    static std::unordered_set<int> initialized;
    std::lock_guard<std::mutex> lock(mutex);
    if (initialized.count(device) == 0) {
        C10_CUDA_CHECK(
            init_decode_v11_model()
        );

        initialized.insert(device);
    }
}
// PyTorch Tensor 接口
torch::Tensor decode_forward(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    int64_t warps,
    int64_t splits,
    double scale
) {
    // 1. Device 检查
    TORCH_CHECK(
        q.is_cuda() &&
        k.is_cuda() &&
        v.is_cuda(),
        "Q/K/V must be CUDA tensors"
    );
    TORCH_CHECK(
        q.device() == k.device() &&
        q.device() == v.device(),
        "Q/K/V must be on the same device"
    );
    // 2. 数据类型检查
    TORCH_CHECK(
        q.scalar_type() == at::kHalf &&
        k.scalar_type() == at::kHalf &&
        v.scalar_type() == at::kHalf,
        "Q/K/V must be FP16"
    );
    // 3. Shape 检查
    TORCH_CHECK(
        q.dim() == 4 &&
        k.dim() == 4 &&
        v.dim() == 4,
        "Q/K/V must be 4D tensors"
    );
    TORCH_CHECK(
        q.size(2) == 1,
        "Decode requires Nq == 1"
    );
    TORCH_CHECK(
        k.sizes() == v.sizes(),
        "K/V shapes must match"
    );
    TORCH_CHECK(
        q.size(0) == k.size(0),
        "Batch sizes must match"
    );
    TORCH_CHECK(
        q.size(3) == k.size(3),
        "Head dimensions must match"
    );
    int64_t B   = q.size(0);
    int64_t Hq  = q.size(1);
    int64_t Hkv = k.size(1);
    int64_t N   = k.size(2);
    int64_t D   = q.size(3);
    TORCH_CHECK(
        B > 0 && Hq > 0 &&
        Hkv > 0 && N > 0,
        "Invalid tensor shape"
    );
    TORCH_CHECK(
        B <= 65535 &&
        Hq <= INT_MAX &&
        Hkv <= INT_MAX &&
        N <= INT_MAX - 128,
        "Tensor dimensions exceed kernel limits"
    );
    TORCH_CHECK(
        D == 64 || D == 128,
        "Only D=64/128 is supported"
    );
    TORCH_CHECK(
        Hq % Hkv == 0 &&
        Hq / Hkv <= 8,
        "Unsupported GQA group size"
    );
    // 4. WARPS/SPLITS 检查
    TORCH_CHECK(
        warps == 1 || warps == 2 ||
        warps == 4 || warps == 8,
        "WARPS must be 1/2/4/8"
    );
    TORCH_CHECK(
        splits >= 1 && splits <= 64,
        "SPLITS must be in [1,64]"
    );
    TORCH_CHECK(
        std::isfinite(static_cast<float>(scale)) &&
        static_cast<float>(scale) > 0.0f,
        "Invalid attention scale"
    );
    // 5. 最后一维连续性检查
    TORCH_CHECK(
        q.stride(3) == 1 &&
        k.stride(3) == 1 &&
        v.stride(3) == 1,
        "Last dimension must be contiguous"
    );
    // Q: 4B alignment
    // K/V: 16B alignment
    check_alignment(q, 2, "Q");
    check_alignment(k, 8, "K");
    check_alignment(v, 8, "V");
    // 6. 切换到正确的 CUDA Device
    const c10::cuda::CUDAGuard guard(
        q.device()
    );
    // 7. 获取 PyTorch Current Stream
    cudaStream_t stream =
        at::cuda::getCurrentCUDAStream(
            q.get_device()
        ).stream();
    // 仅需要大于48KiB动态SMEM时初始化
    if (D == 128 && warps == 8) {
        ensure_decode_initialized(
            q.get_device()
        );
    }
    // 8. 分配输出 Tensor
    auto output = torch::empty(
        {B, 1, Hq, D},
        q.options()
    );
    // 9. 分配 Workspace
    size_t workspace_bytes =
        decode_v11_workspace_bytes(
            static_cast<int>(B),
            static_cast<int>(Hq),
            static_cast<int>(D),
            static_cast<int>(splits)
        );

    auto workspace = torch::empty(
        {
            static_cast<int64_t>(workspace_bytes / sizeof(float))
        },
        q.options().dtype(at::kFloat)
    );
    // 10. 获取底层 CUDA 指针
    const half* Q =
        reinterpret_cast<const half*>(
            q.data_ptr<at::Half>()
        );
    const half* K =
        reinterpret_cast<const half*>(
            k.data_ptr<at::Half>()
        );
    const half* V =
        reinterpret_cast<const half*>(
            v.data_ptr<at::Half>()
        );
    half* O =
        reinterpret_cast<half*>(
            output.data_ptr<at::Half>()
        );
    // 11. 启动 Decode Kernel
    C10_CUDA_CHECK(
        run_decode_v11_model(
            Q, K, V, O,
            workspace.data_ptr<float>(),
            workspace_bytes,
            static_cast<int>(B),
            static_cast<int>(Hq),
            static_cast<int>(Hkv),
            static_cast<int>(N),
            static_cast<int>(D),
            static_cast<int>(warps),
            static_cast<int>(splits),
            static_cast<float>(scale),
            get_stride(q),
            get_stride(k),
            get_stride(v),
            stream
        )
    );
    return output;
}