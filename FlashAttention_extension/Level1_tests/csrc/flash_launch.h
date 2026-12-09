#pragma once

#include<cuda_runtime.h>
#include<cuda_fp16.h>

cudaError_t run_v32(
    const half* Q,const half* K,const half* V,half* O,
    int B,int H,int N,int d,int w,cudaStream_t stream
);