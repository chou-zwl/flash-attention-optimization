#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstddef>

struct TensorStride {
    int64_t sb;
    int64_t sh;
    int64_t sn;
};
size_t decode_v11_workspace_bytes(int B,int Hq,int D,int splits);
cudaError_t init_decode_v11_model();
cudaError_t run_decode_v11_model(
    const half* Q,
    const half* K,
    const half* V,
    half* O,
    void* workspace,
    size_t workspace_bytes,
    int B,int Hq,int Hkv,int N,int D,
    int warps,int splits,
    float scale,
    TensorStride qs,
    TensorStride ks,
    TensorStride vs,
    cudaStream_t stream
);