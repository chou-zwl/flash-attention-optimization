// V8a: 64-bit vector loads and register-only fragment rearrangement.
#include "decode_common.cuh"

__device__ __forceinline__ uint2 v8a_load64(
    const half* base, int row, int col, int D, int valid
) {
    if (row >= valid) return make_uint2(0, 0);
    return *reinterpret_cast<const uint2*>(base + row * D + col);
}

// Exchange one lane-index bit with the register-pair index.
template<int BIT>
__device__ __forceinline__ void v8a_swap(
    uint32_t& x, uint32_t& y, int c
) {
    bool b = (c & BIT) != 0;
    uint32_t z = __shfl_xor_sync(0xffffffffu, b ? x : y, BIT);
    if (b) x = z;
    else y = z;
}

template<int D>
__device__ __forceinline__ void v8a_k(
    const half* base, int k, int lane, int valid, uint32_t (&a)[4]
) {
    int r = lane / 4;
    int c = lane % 4;
    uint2 lo = v8a_load64(base, r, k * 16 + 4 * c, D, valid);
    uint2 hi = v8a_load64(base, r + 8, k * 16 + 4 * c, D, valid);

    v8a_swap<1>(lo.x, lo.y, c);
    v8a_swap<2>(lo.x, lo.y, c);
    v8a_swap<1>(hi.x, hi.y, c);
    v8a_swap<2>(hi.x, hi.y, c);

    a[0] = lo.x;
    a[1] = hi.x;
    a[2] = lo.y;
    a[3] = hi.y;
}

// Exchange adjacent token rows, then pack equal dimensions together.
__device__ __forceinline__ uint2 v8a_transpose_pair(uint2 v, int odd) {
    uint32_t other = __shfl_xor_sync(0xffffffffu, odd ? v.x : v.y, 4);
    uint32_t e = odd ? other : v.x;
    uint32_t o = odd ? v.y : other;
    return make_uint2(
        (e & 65535u) | (o << 16),
        (e >> 16) | (o & 0xffff0000u)
    );
}

__device__ __forceinline__ uint32_t v8a_v_gather(uint2 v, int src, int word) {
    uint32_t x = __shfl_sync(0xffffffffu, v.x, src);
    uint32_t y = __shfl_sync(0xffffffffu, v.y, src);
    return word ? y : x;
}

template<int D>
__device__ __forceinline__ void v8a_v(
    const half* base, int d, int lane, int valid, uint32_t (&a)[4]
) {
    int r = lane / 4;
    int c = lane % 4;
    int odd = r & 1;
    int token = 2 * c + odd;
    int col = d * 16 + 4 * (r / 2);

    uint2 lo = v8a_transpose_pair(v8a_load64(base, token, col, D, valid), odd);
    uint2 hi = v8a_transpose_pair(v8a_load64(base, token + 8, col, D, valid), odd);

    int src = 4 * (r / 2) + c;
    int word = r & 1;
    a[0] = v8a_v_gather(lo, src, word);
    a[1] = v8a_v_gather(lo, src + 16, word);
    a[2] = v8a_v_gather(hi, src, word);
    a[3] = v8a_v_gather(hi, src + 16, word);
}

template<int D, int W, int G = 8>
__global__ void decode_group_v8a(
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

    __shared__ float pm[W][G], pl[W][G], pa[W][G][D];
    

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

    for (int j = start + 16 * w; j < end; j += 16 * W) {
        int valid = min(16, end - j);
        float s[4] = {};

        // QK: K * Q^T.
        #pragma unroll
        for (int k = 0; k < D / 16; ++k) {
            const half* base = K + ko + (size_t)j * D;
            uint32_t a[4];
            v8a_k<D>(base, k, lane, valid, a);
            dec_mma(a, qb[k], s);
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

        // PV: V^T * P^T, with persistent FP32 accumulators.
        #pragma unroll
        for (int d = 0; d < D / 16; ++d) {
            const half* base = V + ko + (size_t)j * D;
            uint32_t a[4];
            v8a_v<D>(base, d, lane, valid, a);
            acc[d][0] *= a0;
            acc[d][1] *= a1;
            acc[d][2] *= a0;
            acc[d][3] *= a1;
            dec_mma(a, pb, acc[d]);
        }
    }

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
