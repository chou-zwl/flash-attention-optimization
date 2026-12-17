// Benchmark-only launcher. Kernel sources are included unchanged.
#include <algorithm>
#include <cmath>
#include <cuda_runtime.h>
#include "decodeflash_v1.cu"
#include "decodeflash_v2.cu"
#include "decodeflash_v3.cu"
#include "decode_v4.cu"
#define grouped_merge legacy_grouped_merge
#include "decode_v5.cu"
#define dec_pack legacy_dec_pack
#define dec_mma legacy_dec_mma
#include "decode_v6.cu"
#undef dec_mma
#undef dec_pack
#undef grouped_merge
#include "decode_common.cuh"
#include "decode_v7.cu"
#include "decode_v8a.cu"
#include "decode_v8b.cu"
#include "decode_v9.cu"
#include "decode_v10.cu"
#include "decode_v11.cu"

struct Args {
    int b, h, hk, n, d, w, s;
    const half *q, *k, *v;
    half* o;
    float *m, *l, *a;
    cudaStream_t stream;
};
// Version IDs: 8 = V8a, 80 = V8b. Return -1 for unsupported configurations.
struct Plan {
    const void* main = nullptr;
    const void* combine = nullptr;
    dim3 grid;
    int threads = 0;
    size_t shared = 0;
};
template<int D, int W>
Plan make_plan(int version, const Args& x) {
    Plan p;
    p.grid = dim3(x.h, x.b, x.s);
    p.threads = W * 32;
    switch (version) {
        case 1:
            if constexpr (D == 64 && W == 1) p.main = (const void*)decode_fused_v1;
            break;
        case 2: p.main = (const void*)decode_fused_v2<D,W>; break;
        case 3: p.main = (const void*)decode_fused_v3<D,W>; break;
        case 4: p.main = (const void*)decode_splitkv_v4<D,W>;
                p.combine = (const void*)decode_combine_v4<D>; break;
        case 5: p.main = (const void*)decode_group_v5<D,W>; break;
        case 6:
            // V6 uses static SMEM; avoid instantiations exceeding 48 KiB.
            if constexpr (W * (64*D + 256 + 512 + 32 + 32*(D+2)) <= 49152)
                p.main = (const void*)decode_group_v6<D,W>;
            break;
        case 7: p.main = (const void*)decode_group_v7<D,W>; break;
        case 8: p.main = (const void*)decode_group_v8a<D,W>; break;
        case 80: p.main = (const void*)decode_group_v8b<D,W>; break;
        case 9: p.main = (const void*)decode_group_v9<D,W>; break;
        case 10: p.main = (const void*)decode_group_v10<D,W>;
                 p.shared = std::max(size_t(W)*128*D, size_t(W)*8*(D+2)*sizeof(float)); break;
        case 11: p.main = (const void*)decode_group_v11<D,W>;
                 p.shared = std::max(size_t(W)*64*D, size_t(W)*8*(D+2)*sizeof(float)); break;
    }
    if (version <= 3) p.grid.z = 1;
    if (version == 1 || version == 2) p.grid = dim3(1);
    if (version >= 5) {
        p.grid.x = x.hk;
        p.combine = (const void*)decode_combine<D>;
    }
    return p;
}
template<int D>
Plan select_w(int version, const Args& x) {
    switch (x.w) {
        case 1: return make_plan<D,1>(version,x);
        case 2: return make_plan<D,2>(version,x);
        case 4: return make_plan<D,4>(version,x);
        case 8: return make_plan<D,8>(version,x);
        default: return {};
    }
}
Plan select_plan(int version, const Args& x) {
    if (x.b < 1 || x.h < 1 || x.hk < 1 || x.h % x.hk || x.n < 1 || x.s < 1 || x.s > x.n) return {};
    if (version <= 2 && (x.b != 1 || x.h != 1 || x.hk != 1)) return {};
    if (version <= 3 && x.s != 1) return {};
    if (version >= 5 && x.h/x.hk > 8) return {};
    if (x.d == 64) return select_w<64>(version,x);
    if (x.d == 128) return select_w<128>(version,x);
    return {};
}
extern "C" const char* bench_error(int code) {
    return code == -1 ? "unsupported configuration" : cudaGetErrorString(static_cast<cudaError_t>(code));
}
extern "C" int bench_prepare(int version, int b, int h, int hk, int n, int d, int w, int s) {
    Args x{};
    x.b=b; x.h=h; x.hk=hk; x.n=n; x.d=d; x.w=w; x.s=s;
    Plan p = select_plan(version,x);
    if (!p.main) return -1;
    int device, limit;
    cudaError_t e = cudaGetDevice(&device);
    if (e != cudaSuccess) return e;
    e = cudaDeviceGetAttribute(&limit,cudaDevAttrMaxSharedMemoryPerBlockOptin,device);
    if (e != cudaSuccess) return e;
    cudaFuncAttributes a{};
    e = cudaFuncGetAttributes(&a,p.main);
    if (e != cudaSuccess) return e;
    if (p.shared + a.sharedSizeBytes > static_cast<size_t>(limit) || p.threads > a.maxThreadsPerBlock) return -1;
    if (p.shared) {
        e = cudaFuncSetAttribute(p.main,cudaFuncAttributeMaxDynamicSharedMemorySize,static_cast<int>(p.shared));
        if (e != cudaSuccess) return e;
    }
    return 0;
}
extern "C" int bench_launch(int version, int b, int h, int hk, int n, int d, int w, int s,
                            const half* q, const half* k, const half* v, half* o,
                            float* m, float* l, float* a, cudaStream_t stream) {
    Args x{b,h,hk,n,d,w,s,q,k,v,o,m,l,a,stream};
    Plan p = select_plan(version,x);
    if (!p.main) return -1;
    float scale = 1.0f / std::sqrt(float(d));
    cudaError_t e;
    if (version <= 2) {
        void* params[] = {&q,&k,&v,&o,&n,&scale};
        e = cudaLaunchKernel(p.main,p.grid,p.threads,params,0,stream);
    } else if (version == 3) {
        void* params[] = {&q,&k,&v,&o,&h,&hk,&n,&scale};
        e = cudaLaunchKernel(p.main,p.grid,p.threads,params,0,stream);
    } else {
        void* params[] = {&q,&k,&v,&m,&l,&a,&h,&hk,&n,&s,&scale};
        e = cudaLaunchKernel(p.main,p.grid,p.threads,params,p.shared,stream);
    }
    if (e != cudaSuccess || !p.combine) return e;
    void* params[] = {&m,&l,&a,&o,&h,&s};
    return cudaLaunchKernel(p.combine,dim3(h,b),d,params,s*sizeof(float),stream);
}
extern "C" int bench_set_device(int device) {
    return cudaSetDevice(device);
}
extern "C" int bench_l2_bytes() {
    int device = 0, bytes = 0;
    if (cudaGetDevice(&device) != cudaSuccess) return 0;
    if (cudaDeviceGetAttribute(&bytes,cudaDevAttrL2CacheSize,device) != cudaSuccess) return 0;
    return bytes;
}
