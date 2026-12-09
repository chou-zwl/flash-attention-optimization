#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

struct TensorStride {  //单位是元素，不是字节
    int64_t sb;
    int64_t sh;
    int64_t sn;
};

cudaError_t run_v32(
    const half* Q,
    const half* K,
    const half* V,
    half* O,
    int B,
    int Hq,
    int Hkv,
    int N,
    int d,
    int w,
    TensorStride qs,
    TensorStride ks,
    TensorStride vs,
    bool causal,
    cudaStream_t stream
);