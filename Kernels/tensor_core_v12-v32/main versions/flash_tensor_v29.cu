#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>
//swizzle
__device__ __forceinline__
void cp_async_16B(half* dst, const half* src){
    uint32_t addr=static_cast<uint32_t>(
        __cvta_generic_to_shared(dst));
    asm volatile(
        "cp.async.cg.shared.global [%0],[%1],16;"
        :
        :"r"(addr),"l"(src)
        :"memory"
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
__device__ __forceinline__
void load_b(uint32_t* b,const half* ptr){
    uint32_t addr=static_cast<uint32_t>(
        __cvta_generic_to_shared(ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 "
        "{%0,%1},[%2];"
        :"=r"(b[0]),"=r"(b[1])
        :"r"(addr)
        :"memory"
    );
}
// B: 物理布局为16x8 Row Major
__device__ __forceinline__
void load_b_trans(uint32_t* b,const half* ptr){
    uint32_t addr=static_cast<uint32_t>(
        __cvta_generic_to_shared(ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 "
        "{%0,%1},[%2];"
        :"=r"(b[0]),"=r"(b[1])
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
    return row*D+(col^((row&7)<<3));
}
// K/V异步搬运
template<int THREADS,int Bc,int D>
__device__ __forceinline__
void prefetch_kv(
    half* kh,
    half* vh,
    const half* K,
    const half* V,
    int tid
){
    #pragma unroll
    for(int i=tid*8;i<Bc*D;i+=THREADS*8){
        int row=i/D;
        int col=i%D;
        int idx=swizzle<D>(row,col);
        cp_async_16B(kh+idx,K+i);
        cp_async_16B(vh+idx,V+i);
    }
}

// FlashAttention V28
template<int WARPS>
__global__ void flashattention_v29_mma(
    const half* __restrict__ Q,
    const half* __restrict__ K,
    const half* __restrict__ V,
    float* __restrict__ O,
    int N
){
    static_assert(WARPS==2 || WARPS==4,
                  "WARPS must be 2 or 4");
    constexpr int THREADS=WARPS*32;
    constexpr int B=WARPS*16;
    constexpr int Bc=32;
    constexpr int D=64;
    constexpr float scale=0.125f;
    // Shared Memory
    __shared__ __align__(16) half qh[B*D];
    __shared__ __align__(16) half kh[2][Bc*D];
    __shared__ __align__(16) half vh[2][Bc*D];
    const int tid=threadIdx.x;
    const int warp=tid/32;
    const int lane=tid%32;
    const int qb=blockIdx.x*B;
    const int warp_row=warp*16;
    const int row=lane/4;
    const int col=(lane%4)*2;
    // 历史状态：始终保留在寄存器中
    float m0=-INFINITY;
    float m1=-INFINITY;
    float l0=0.f;
    float l1=0.f;
    float acc[8][4]={0.f};
    // 加载Q
    #pragma unroll
    for(int i=tid*8;i<B*D;i+=THREADS*8){
        int row=i/D;
        int col=i%D;
        int idx=swizzle<D>(row,col);
        cp_async_16B(qh+idx,Q+qb*D+i);
    }
    cp_async_commit();
    // 预加载第一个K/V Tile
    prefetch_kv<THREADS,Bc,D>(kh[0],vh[0],K,V,tid);
    cp_async_commit();
    cp_async_wait();
    __syncthreads();
    // KV Tile循环
    for(int kb=0;kb<N;kb+=Bc){
        const int cur=(kb/Bc)&1;
        const int next=cur^1;
        // 1. 异步预取下一块K/V
        if(kb+Bc<N){
            prefetch_kv<THREADS,Bc,D>(
                kh[next],
                vh[next],
                K+(kb+Bc)*D,
                V+(kb+Bc)*D,
                tid
            );
            cp_async_commit();
        }
        // 2. QK MMA Q: 16x64 K: 32x64 S: 16x32 
        float s[4][4]={0.f};
        {
            uint32_t a[4];
            uint32_t b[2];
            #pragma unroll
            for(int k=0;k<D;k+=16){ //K方向分块
                int rowQ=warp_row+lane%16;
                int colQ=(lane/16)*8+k;

                const half* ptrQ=qh+swizzle<D>(rowQ,colQ);
                load_a(a,ptrQ);
                #pragma unroll
                for(int n=0;n<Bc;n+=8){ //N方向分块
                    int rowK=n+lane%8;
                    int colK=((lane/8)%2)*8+k;
                    const half* ptrK=
                        kh[cur]+swizzle<D>(rowK,colK);
                    load_b(b,ptrK);
                    mma(a,b,s[n/8]);
                }
            }
        }
        // 3. Scale + 行最大值归约
        float max0=-INFINITY;
        float max1=-INFINITY;
        #pragma unroll
        for(int n=0;n<4;n++){
            s[n][0]*=scale;
            s[n][1]*=scale;
            s[n][2]*=scale;
            s[n][3]*=scale;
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
        for(int n=0;n<8;n++){
            acc[n][0]*=alpha0;
            acc[n][1]*=alpha0;
            acc[n][2]*=alpha1;
            acc[n][3]*=alpha1;
        }
        // 8. PV MMA P:  16x32 V:  32x64 acc: 16x64
        {
            uint32_t b[2];
            #pragma unroll
            for(int k=0;k<Bc;k+=16){
                #pragma unroll
                for(int n=0;n<D;n+=8){
                    int rowV=k+lane%16;
                    int colV=n;
                    const half* ptrV=
                        vh[cur]+swizzle<D>(rowV,colV);
                    load_b_trans(b,ptrV);
                    mma(p[k/16],b,acc[n/8]);
                }
            }
        }
        // 9. 等待下一块K/V搬运完成
        if(kb+Bc<N){
            cp_async_wait();
            __syncthreads();
        }
    }
    // 最终归一化并写回Global Memory
    float inv0=1.f/l0;
    float inv1=1.f/l1;
    int r=qb+warp_row+row;
    #pragma unroll
    for(int n=0;n<8;n++){
        int c=col+n*8;
        O[r*D+c]=acc[n][0]*inv0;
        O[r*D+c+1]=acc[n][1]*inv0;
        O[(r+8)*D+c]=acc[n][2]*inv1;
        O[(r+8)*D+c+1]=acc[n][3]*inv1;
    }
}
// Host Launch
void launch_v29_2warp(
    const half* Q,
    const half* K,
    const half* V,
    float* O,
    int N
){
    flashattention_v29_mma<2>
        <<<N/32,64>>>(Q,K,V,O,N);
}

void launch_v29_4warp(
    const half* Q,
    const half* K,
    const half* V,
    float* O,
    int N
){
    flashattention_v29_mma<4>
        <<<N/64,128>>>(Q,K,V,O,N);
}