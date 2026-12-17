// V11: alternating K/V prefetch, two full warp-private tiles, storage reused for merge.
#include "decode_common.cuh"

// XOR the 8-half segment bit with row bit 2. Each 8-row matrix
// then uses all eight distinct 16-byte bank groups.
__device__ __forceinline__ int v11_offset(int row, int col) {
    return row * 16 + (col ^ ((row & 4) << 1));
}

__device__ __forceinline__ void v11_copy16(
    half* dst, const half* src, int valid_bytes
) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(addr), "l"(src), "r"(valid_bytes) : "memory"
    );
}

// One async group for a complete K or V tile.
template<int D>
__device__ __forceinline__ void v11_prefetch(
    const half* base, half (&tile)[D/16][256], int lane, int valid) {
    int row = lane / 2, col = (lane % 2) * 8;
    #pragma unroll
    for (int k = 0; k < D/16; ++k) {
        const half* src = row < valid ? base + row*D + k*16 + col : base;
        v11_copy16(tile[k] + v11_offset(row,col), src, row < valid ? 16 : 0);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ void v11_wait() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncwarp();
}

template<bool TRANS>
__device__ __forceinline__ void v11_read(
    half* tile, int lane, uint32_t (&a)[4]
) {
    // x4 addresses: four groups of eight lanes, one address per row.
    // K: (row block, col block) = (0,0),(1,0),(0,1),(1,1).
    // V^T: reverse the two off-diagonal blocks before transposing.
    int matrix = lane / 8;
    int mr = lane % 8 + 8 * (TRANS ? matrix / 2 : matrix % 2);
    int mc = 8 * (TRANS ? matrix % 2 : matrix / 2);
    uint32_t addr = static_cast<uint32_t>(
        __cvta_generic_to_shared(tile + v11_offset(mr, mc))
    );

    if constexpr (TRANS) {
        asm volatile(
            "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 "
            "{%0, %1, %2, %3}, [%4];\n"
            : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
            : "r"(addr) : "memory"
        );
    } else {
        asm volatile(
            "ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
            "{%0, %1, %2, %3}, [%4];\n"
            : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
            : "r"(addr) : "memory"
        );
    }

    // Caller synchronizes before overwriting a tile.
}

template<int D, int W, int G = 8>
__global__ void decode_group_v11(
    const half* Q, const half* K, const half* V,
    float* M, float* L, float* A,
    int Hq, int Hkv, int N, int S, float scale
) {
    const int lane = threadIdx.x % 32;
    const int w = threadIdx.x / 32;
    const int r = lane / 4;
    const int t = 2 * (lane % 4);
    const int gs = Hq / Hkv;

    const size_t qo = ((size_t)blockIdx.y * Hq + blockIdx.x * gs) * D;
    const size_t ko = ((size_t)blockIdx.y * Hkv + blockIdx.x) * N * D;
    const int start = (int)((int64_t)blockIdx.z * N / S);
    const int end = (int)((int64_t)(blockIdx.z + 1) * N / S);

    struct Merge { float pm[W][G], pl[W][G], pa[W][G][D]; };
    extern __shared__ __align__(16) unsigned char storage[];
    auto& tile = *reinterpret_cast<half (*)[W][2][D/16][256]>(storage);

    uint32_t qb[D / 16][2];
    float acc[D / 16][4] = {};

    // Keep Q fragments in registers throughout the KV loop.
    #pragma unroll
    for (int k = 0; k < D / 16; ++k) {
        int x = k * 16 + t;
        qb[k][0] = r < gs ? dec_pair(Q + qo + r * D + x) : 0;
        qb[k][1] = r < gs ? dec_pair(Q + qo + r * D + x + 8) : 0;
    }

    float m0 = -CUDART_INF_F, m1 = -CUDART_INF_F;
    float l0 = 0.f, l1 = 0.f;

    int first = start + 16 * w;
    if (first < end) {
        v11_prefetch<D>(K + ko + (size_t)first * D,
            tile[w][0], lane, min(16, end - first));
    }
    for (int j = first; j < end; j += 16 * W) {
        int valid = min(16, end - j);
        float s[4] = {};
        // K ready; V buffer is free (previous PV has finished).
        v11_wait();
        v11_prefetch<D>(V + ko + (size_t)j * D, tile[w][1], lane, valid);
        #pragma unroll
        for (int k = 0; k < D / 16; ++k) {
            uint32_t a[4];
            v11_read<false>(tile[w][0][k], lane, a);
            dec_mma(a, qb[k], s);
        }

        // All lanes finished reading K before any lane overwrites it.
        __syncwarp();
        int next = j + 16 * W;
        if (next < end) {
            v11_prefetch<D>(K + ko + (size_t)next * D,
                tile[w][0], lane, min(16, end - next));
        }

        s[0] = (r < valid && t < gs) ? s[0] * scale : -CUDART_INF_F;
        s[1] = (r < valid && t + 1 < gs) ? s[1] * scale : -CUDART_INF_F;
        s[2] = (r + 8 < valid && t < gs) ? s[2] * scale : -CUDART_INF_F;
        s[3] = (r + 8 < valid && t + 1 < gs) ? s[3] * scale : -CUDART_INF_F;

        // Online softmax, independently for each query head.
        float mx0 = fmaxf(s[0], s[2]);
        float mx1 = fmaxf(s[1], s[3]);
        #pragma unroll
        for (int delta = 16; delta >= 4; delta /= 2) {
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, delta));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, delta));
        }

        float nm0 = fmaxf(m0, mx0), nm1 = fmaxf(m1, mx1);
        float a0 = t < gs ? expf(m0 - nm0) : 0.f;
        float a1 = t + 1 < gs ? expf(m1 - nm1) : 0.f;
        float p0 = (r < valid && t < gs) ? expf(s[0] - nm0) : 0.f;
        float p1 = (r < valid && t + 1 < gs) ? expf(s[1] - nm1) : 0.f;
        float p2 = (r + 8 < valid && t < gs) ? expf(s[2] - nm0) : 0.f;
        float p3 = (r + 8 < valid && t + 1 < gs) ? expf(s[3] - nm1) : 0.f;

        float z0 = p0 + p2, z1 = p1 + p3;
        #pragma unroll
        for (int delta = 16; delta >= 4; delta /= 2) {
            z0 += __shfl_xor_sync(0xffffffff, z0, delta);
            z1 += __shfl_xor_sync(0xffffffff, z1, delta);
        }
        l0 = a0 * l0 + z0;
        l1 = a1 * l1 + z1;
        m0 = nm0;
        m1 = nm1;

        // Repack score C fragments into PV B fragments (unchanged from V7).
        uint32_t lo = dec_pack(__float2half_rn(p0), __float2half_rn(p1));
        uint32_t hi = dec_pack(__float2half_rn(p2), __float2half_rn(p3));
        int src0 = 4 * t + r / 2;
        int src1 = 4 * (t + 1) + r / 2;
        int shift = 16 * (r % 2);
        uint32_t x0 = __shfl_sync(0xffffffff, lo, src0);
        uint32_t x1 = __shfl_sync(0xffffffff, lo, src1);
        uint32_t y0 = __shfl_sync(0xffffffff, hi, src0);
        uint32_t y1 = __shfl_sync(0xffffffff, hi, src1);
        uint32_t pb[2] = {
            ((x0 >> shift) & 65535u) | (((x1 >> shift) & 65535u) << 16),
            ((y0 >> shift) & 65535u) | (((y1 >> shift) & 65535u) << 16)
        };

        // V is the older group. Keep next K in flight during PV.
        if (next < end) {
            asm volatile("cp.async.wait_group 1;" ::: "memory");
            __syncwarp();
        } else {
            v11_wait();
        }
        #pragma unroll
        for (int d = 0; d < D / 16; ++d) {
            uint32_t a[4];
            v11_read<true>(tile[w][1][d], lane, a);
            acc[d][0] *= a0;
            acc[d][1] *= a1;
            acc[d][2] *= a0;
            acc[d][3] *= a1;
            dec_mma(a, pb, acc[d]);
        }
        __syncwarp();
    }
    // All warps have drained their copies before aliasing the staging storage.
    __syncthreads();
    auto& merge = *reinterpret_cast<Merge*>(storage);
    auto& pm = merge.pm;
    auto& pl = merge.pl;
    auto& pa = merge.pa;

    // Write partial states, then merge warps using the original V7 layout.
    if (r == 0) {
        if (t < gs) {
            pm[w][t] = m0;
            pl[w][t] = l0;
        }
        if (t + 1 < gs) {
            pm[w][t + 1] = m1;
            pl[w][t + 1] = l1;
        }
    }

    #pragma unroll
    for (int d = 0; d < D / 16; ++d) {
        int x = d * 16 + r;
        if (t < gs) {
            pa[w][t][x] = acc[d][0];
            pa[w][t][x + 8] = acc[d][2];
        }
        if (t + 1 < gs) {
            pa[w][t + 1][x] = acc[d][1];
            pa[w][t + 1][x + 8] = acc[d][3];
        }
    }
    grouped_merge<D, W, G>(pm, pl, pa, M, L, A, Hq, S, gs);
}
