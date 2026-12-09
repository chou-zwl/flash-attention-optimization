#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>
#include "flash_launch.h"
//swizzle+K/V ldmatrix.x4+Q寄存器常驻+Qtile复用V的shared空间
__device__ __forceinline__
void cp_async_16B_zfill(
    void* dst,const void* src,
    bool valid
){
    uint32_t smem_addr =static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    int src_size = valid ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global "
        "[%0], [%1], 16, %2;\n"
        :
        : "r"(smem_addr),
          "l"(src),
          "r"(src_size)
        : "memory"
    );
}
__device__ __forceinline__
void cp_async_commit(){
    asm volatile(
        "cp.async.commit_group;"
        :
        :
        :"memory"
    );
}
__device__ __forceinline__
void cp_async_wait(){
    asm volatile(
        "cp.async.wait_group 0;"
        :
        :
        :"memory"
    );
}
// ldmatrix
// A: 16x16, Row Major
__device__ __forceinline__
void load_a(uint32_t* a,const half* ptr){
    uint32_t addr=static_cast<uint32_t>(
        __cvta_generic_to_shared(ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
        "{%0,%1,%2,%3},[%4];"
        :"=r"(a[0]),"=r"(a[1]),
         "=r"(a[2]),"=r"(a[3])
        :"r"(addr)
        :"memory"
    );
}
// B: 物理布局为8x16，对应逻辑16x8 Column Major
// B: 物理布局为16x8 Row Major
__device__ __forceinline__ void load_b_x4_trans(uint32_t *b,const half* ptr){
    uint32_t addr=static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 "
        "{%0,%1,%2,%3},[%4];"
        :"=r"(b[0]),"=r"(b[1]),"=r"(b[2]),"=r"(b[3])
        :"r"(addr)
        :"memory"
    );
}
// mma.sync
__device__ __forceinline__
void mma(const uint32_t* a,const uint32_t* b,float* c){
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},"
        "{%4,%5,%6,%7},"
        "{%8,%9},"
        "{%0,%1,%2,%3};"
        :"+f"(c[0]),"+f"(c[1]),
         "+f"(c[2]),"+f"(c[3])
        :"r"(a[0]),"r"(a[1]),
         "r"(a[2]),"r"(a[3]),
         "r"(b[0]),"r"(b[1])
    );
}
// FP32 -> FP16x2
__device__ __forceinline__
uint32_t pack(float x,float y){
    uint32_t reg;
    asm volatile(
        "cvt.rn.f16x2.f32 %0,%1,%2;"
        :"=r"(reg)
        :"f"(y),"f"(x)
    );
    return reg;
}
template<int D>
__device__ __forceinline__ int swizzle(int row,int col){
    return row*D+(col^((row&((D/8<8?D/8:8)-1))<<3));
}
// K/V异步搬运
template<int THREADS,int Bc,int D>
__device__ __forceinline__
void prefetch_kv(
    half* kh,half* vh,
    const half* K,const half* V,
    int tid,
    int64_t stride_kn,int64_t stride_vn,
    int kb,int N
){
    #pragma unroll
    for(int i=tid*8;i<Bc*D;i+=THREADS*8){
        int row=i/D;
        int col=i%D;
        int idx=swizzle<D>(row,col);
        const int64_t k_idx=int64_t(kb)+row;
        const bool valid=k_idx<N;
        //KV寻址3：定位tile内部的行和列
        const half* srcK =valid?
            K + int64_t(row) * stride_kn + col:K;
        const half* srcV =valid?
            V + int64_t(row) * stride_vn + col:V;
        cp_async_16B_zfill(kh + idx, srcK,valid);
        cp_async_16B_zfill(vh + idx, srcV,valid);
    }
}

template<int WARPS,int D>
__global__ void flashattention_v32_mma(
    const half* __restrict__ Q,
    const half* __restrict__ K,
    const half* __restrict__ V,
    half* __restrict__ O,
    int N,
    int Hkv,
    TensorStride qs,
    TensorStride ks,
    TensorStride vs,
    bool causal
){
    //转换成GQA机制，多个Qhead共享一组KVhead;并且使用stride计算各自的偏移
    const int batch = blockIdx.z;
    const int Hq = gridDim.y;
    const int q_head = blockIdx.y;
    
    const int group_size = Hq / Hkv;
    const int kv_head = q_head / group_size;
    
    // Q 的基地址
    Q += int64_t(batch) * qs.sb
       + int64_t(q_head) * qs.sh;
    //KV寻址1：定位batch和KV head
    // K 的基地址
    K += int64_t(batch) * ks.sb
       + int64_t(kv_head) * ks.sh;
    
    // V 的基地址
    V += int64_t(batch) * vs.sb
       + int64_t(kv_head) * vs.sh;
    
    // O 暂时保持连续 BHND 布局
    // O 使用连续 BNHD 布局
    O += size_t(batch) * N * Hq * D
      + size_t(q_head) * D;
    const int64_t stride_on = int64_t(Hq) * D;
    static_assert(WARPS==2 || WARPS==4,
                  "WARPS must be 2 or 4");
    constexpr int THREADS=WARPS*32;
    constexpr int B=WARPS*16;
    constexpr int Bc=32;
    constexpr float scale=D==32?0.1767766952966369f:D==64?0.125f:0.08838834764831845f;
    // Shared Memory
    //__shared__ __align__(16) half qh[B*D];
    __shared__ __align__(16) half kh[2][Bc*D];
    __shared__ __align__(16) half v_storage[2*Bc*D];
    //初始化阶段作用Q缓冲区
    half *qh=v_storage;
    //PV阶段作为V双缓冲区
    half *vh[2]={v_storage,v_storage+Bc*D};
    static_assert(B*D<=2*Bc*D, "Q Tile exceeds reusable storage");
    const int tid=threadIdx.x;
    const int warp=tid/32;
    const int lane=tid%32;
    const int qb=blockIdx.x*B;
    const int warp_row=warp*16;
    const int row=lane/4;
    const int col=(lane%4)*2;
    const int q0=qb+warp_row+row;
    const int q1=q0+8;
    // 当前 CTA 需要访问的 KV Token 范围上限
    const int kv_end = causal? qb+min(B,N-qb):N;
    // 历史状态：始终保留在寄存器中
    float m0=-INFINITY;
    float m1=-INFINITY;
    float l0=0.f;
    float l1=0.f;
    float acc[D/8][4]={0.f};
    // 加载Q
    #pragma unroll
    for(int i = tid * 8;i < B * D;i += THREADS * 8){
          int row = i / D;
          int col = i % D;
          int idx = swizzle<D>(row, col);
          const int64_t q_idx = int64_t(qb) + row;
          const bool valid = q_idx < N;
          const half* src = valid
              ? Q + q_idx * qs.sn + col
              : Q;//无效src置为Q，为了避免构造超出有效存储范围的源指针
          cp_async_16B_zfill(qh + idx,src,valid);
    }
    cp_async_commit();
    cp_async_wait();
    __syncthreads();
    uint32_t qreg[D/16][4];
    #pragma unroll
    for(int k=0;k<D;k+=16){
        int rowQ=warp_row+lane%16;
        int colQ=(lane/16)*8+k;
        const half* ptrQ=qh+swizzle<D>(rowQ,colQ);
        load_a(qreg[k/16],ptrQ);
    }
    __syncthreads();
    // 预加载第一个K/V Tile
    prefetch_kv<THREADS,Bc,D>(kh[0],vh[0],K,V,tid,ks.sn,vs.sn,0,N);
    cp_async_commit();
    cp_async_wait();
    __syncthreads();
    // KV Tile循环
    for(int kb=0;kb<kv_end;kb+=Bc){
        const int cur=(kb/Bc)&1;
        const int next=cur^1;
        // 1. 异步预取下一块K/V  KV寻址2.定位当前KVtile的起始Token
        if(kb+Bc<kv_end){
            prefetch_kv<THREADS,Bc,D>(kh[next],vh[next],
                K + int64_t(kb+Bc)*ks.sn,
                V + int64_t(kb+Bc)*vs.sn,
                tid,
                ks.sn,vs.sn,kb+Bc,N);
            cp_async_commit();
        }
        // 2. QK MMA Q: 16x64 K: 32x64 S: 16x32 
        float s[4][4]={0.f};
        {
            uint32_t b[4];
            #pragma unroll
            for(int k=0;k<D;k+=16){ //K方向分块
                #pragma unroll
                for(int n=0;n<Bc;n+=16){ //N方向分块
                    int rowK=n+lane%8+(lane/16)*8;
                    int colK=((lane/8)%2)*8+k;
                    const half* ptrK=
                        kh[cur]+swizzle<D>(rowK,colK);
                    load_a(b,ptrK);
                    mma(qreg[k/16],b,s[n/8]);
                    mma(qreg[k/16],b+2,s[n/8+1]);
                }
            }
        }
        // 判断当前 KV Tile 是否需要元素级 Mask
        const bool need_mask =(int64_t(kb) + Bc > N)||(causal && int64_t(kb) + Bc - 1 > qb);
        // 3. Scale + 行最大值归约
        float max0=-INFINITY;
        float max1=-INFINITY;
        #pragma unroll
        for(int n=0;n<4;n++){
            s[n][0]*=scale;
            s[n][1]*=scale;
            s[n][2]*=scale;
            s[n][3]*=scale;
            //Casual MASK 
            if(need_mask){
               const int64_t k0 =int64_t(kb) + n * 8 + col;
               const int64_t k1 = k0 + 1;
               if(k0 >= N || (causal && k0 > q0))
                   s[n][0] = -INFINITY;
               if(k1 >= N || (causal && k1 > q0))
                   s[n][1] = -INFINITY;
               if(k0 >= N || (causal && k0 > q1))
                   s[n][2] = -INFINITY;
               if(k1 >= N || (causal && k1 > q1))
                   s[n][3] = -INFINITY;
            }
            max0=fmaxf(max0,s[n][0]);
            max0=fmaxf(max0,s[n][1]);
            max1=fmaxf(max1,s[n][2]);
            max1=fmaxf(max1,s[n][3]);
        }
        max0=fmaxf(
            max0,__shfl_xor_sync(0xffffffff,max0,1));
        max0=fmaxf(
            max0,__shfl_xor_sync(0xffffffff,max0,2));
        max1=fmaxf(
            max1,__shfl_xor_sync(0xffffffff,max1,1));
        max1=fmaxf(
            max1,__shfl_xor_sync(0xffffffff,max1,2));
        // 4. Online Softmax：更新最大值和alpha
        float new_m0=fmaxf(m0,max0);
        float new_m1=fmaxf(m1,max1);

        float alpha0=__expf(m0-new_m0);
        float alpha1=__expf(m1-new_m1);
        // 5. 指数计算与行求和
        float sum0=0.f;
        float sum1=0.f;
        #pragma unroll
        for(int n=0;n<4;n++){
            s[n][0]=__expf(s[n][0]-new_m0);
            s[n][1]=__expf(s[n][1]-new_m0);
            s[n][2]=__expf(s[n][2]-new_m1);
            s[n][3]=__expf(s[n][3]-new_m1);
            sum0+=s[n][0]+s[n][1];
            sum1+=s[n][2]+s[n][3];
        }
        sum0+=__shfl_xor_sync(0xffffffff,sum0,1);
        sum0+=__shfl_xor_sync(0xffffffff,sum0,2);
        sum1+=__shfl_xor_sync(0xffffffff,sum1,1);
        sum1+=__shfl_xor_sync(0xffffffff,sum1,2);
        l0=l0*alpha0+sum0;
        l1=l1*alpha1+sum1;
        m0=new_m0;
        m1=new_m1;
        // 6. FP32 Scores -> FP16 P Fragment
        uint32_t p[2][4];
        #pragma unroll
        for(int k=0;k<2;k++){
            int t0=k*2;
            int t1=k*2+1;
            p[k][0]=pack(s[t0][0],s[t0][1]);
            p[k][1]=pack(s[t0][2],s[t0][3]);
            p[k][2]=pack(s[t1][0],s[t1][1]);
            p[k][3]=pack(s[t1][2],s[t1][3]);
        }
        // 7. 缩放历史acc
        #pragma unroll
        for(int n=0;n<D/8;n++){
            acc[n][0]*=alpha0;
            acc[n][1]*=alpha0;
            acc[n][2]*=alpha1;
            acc[n][3]*=alpha1;
        }
        // 8. PV MMA P:  16x32 V:  32x64 acc: 16x64
        {
            uint32_t b[4];
            #pragma unroll
            for(int k=0;k<Bc;k+=16){
                #pragma unroll
                for(int n=0;n<D;n+=16){
                    int rowV=k+lane%16;
                    int colV=n+(lane/16)*8;
                    const half* ptrV=
                        vh[cur]+swizzle<D>(rowV,colV);
                    load_b_x4_trans(b,ptrV);
                    mma(p[k/16],b,acc[n/8]);
                    mma(p[k/16],b+2,acc[n/8+1]);
                }
            }
        }
        // 9. 等待下一块K/V搬运完成
        if(kb+Bc<kv_end){
            cp_async_wait();
            __syncthreads();
        }
    }
    // 最终归一化并以FP16写回Global Memory
    float inv0=1.f/l0;
    float inv1=1.f/l1;
    int r=qb+warp_row+row;
    #pragma unroll
    for(int n=0;n<D/8;n++){
        int c=col+n*8;
        if(r<N){
           O[int64_t(r)*stride_on+c]=__float2half_rn(acc[n][0]*inv0);
           O[int64_t(r)*stride_on+c+1]=__float2half_rn(acc[n][1]*inv0);
        }
        if(int64_t(r) + 8 < N){
           O[(int64_t(r)+8)*stride_on+c]=__float2half_rn(acc[n][2]*inv1);
           O[(int64_t(r)+8)*stride_on+c+1]=__float2half_rn(acc[n][3]*inv1);
        }
    }
}

template<int D,int W>
static cudaError_t dispatch(
    const half* Q,const half* K,const half* V,
    half* O,
    int B,int Hq,int Hkv,int N,
    TensorStride qs,TensorStride ks,TensorStride vs,
    bool causal,
    cudaStream_t stream
){
    constexpr size_t bytes = 0;
    constexpr int Br = W * 16;
    dim3 grid((N - 1) / Br + 1,Hq,B);
    flashattention_v32_mma<W,D>
        <<<grid, W*32, bytes, stream>>>(
            Q, K, V, O,
            N, Hkv,
            qs, ks, vs,
            causal
        );
    return cudaGetLastError();
}
cudaError_t run_v32(
    const half* Q,const half* K,const half* V,
    half* O,
    int B,int Hq,int Hkv,int N,int d,int w,
    TensorStride qs,TensorStride ks,TensorStride vs,
    bool causal,
    cudaStream_t stream
){
    if(B <= 0 ||Hq <= 0 ||Hkv <= 0 ||N <= 0||Hq % Hkv != 0){
        return cudaErrorInvalidValue;
    }
    switch(d){
    case 32:
        if(w == 2)
            return dispatch<32,2>(
                Q,K,V,O,B,Hq,Hkv,N,
                qs,ks,vs,causal,stream);
        if(w == 4)
            return dispatch<32,4>(
                Q,K,V,O,B,Hq,Hkv,N,
                qs,ks,vs,causal,stream);
        return cudaErrorInvalidValue;
    case 64:
        if(w == 2)
            return dispatch<64,2>(
                Q,K,V,O,B,Hq,Hkv,N,
                qs,ks,vs,causal,stream);
        if(w == 4)
            return dispatch<64,4>(
                Q,K,V,O,B,Hq,Hkv,N,
                qs,ks,vs,causal,stream);
        return cudaErrorInvalidValue;
    case 128:
        if(w == 2)
            return dispatch<128,2>(
                Q,K,V,O,B,Hq,Hkv,N,
                qs,ks,vs,causal,stream);
        if(w == 4)
            return dispatch<128,4>(
                Q,K,V,O,B,Hq,Hkv,N,
                qs,ks,vs,causal,stream);
        return cudaErrorInvalidValue;
    default:
        return cudaErrorInvalidValue;
    }
}