#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <stdint.h>
// Common per-head merge of independent warp states. Empty states have l=0.
template<int D,int W,int G>
__device__ void grouped_merge(float (&pm)[W][G],float (&pl)[W][G],float (&pa)[W][G][D],float* M,float* L,float* A,int Hq,int splits,int gsize){
 __syncthreads();
 int lane=threadIdx.x%32, warp=threadIdx.x/32;
 for(int g=warp;g<gsize;g+=W){
  float m=-CUDART_INF_F,l=0,a[D/32]={};
  for(int w=0;w<W;++w)m=fmaxf(m,pm[w][g]);
  for(int w=0;w<W;++w){float t=pl[w][g]>0?expf(pm[w][g]-m):0; l+=t*pl[w][g];
   #pragma unroll
   for(int i=0;i<D/32;++i)a[i]=fmaf(t,pa[w][g][lane+i*32],a[i]);}
  size_t s=((size_t)blockIdx.y*Hq+blockIdx.x*gsize+g)*splits+blockIdx.z;
  if(lane==0){M[s]=m;L[s]=l;}
  #pragma unroll
  for(int i=0;i<D/32;++i)A[s*D+lane+i*32]=a[i];
 }
}
// Each warp handles independent tokens, sharing K/V registers across all Q heads.
template<int D,int W,int G=8>
__global__ void decode_group_v5(const half* Q,const half* K,const half* V,float* M,float* L,float* A,int Hq,int Hkv,int N,int S,float scale){
 int lane=threadIdx.x%32,w=threadIdx.x/32,gsize=Hq/Hkv;
 size_t qo=((size_t)blockIdx.y*Hq+blockIdx.x*gsize)*D,ko=((size_t)blockIdx.y*Hkv+blockIdx.x)*N*D;
 int start=(int)((int64_t)blockIdx.z*N/S),end=(int)((int64_t)(blockIdx.z+1)*N/S);
 __shared__ float pm[W][G],pl[W][G],pa[W][G][D];
 float q[G][D/32],a[G][D/32]={},m[G],l[G]={};
 #pragma unroll
 for(int g=0;g<G;++g){m[g]=-CUDART_INF_F;
  #pragma unroll
  for(int i=0;i<D/32;++i)q[g][i]=g<gsize?__half2float(Q[qo+g*D+lane+i*32]):0;}
 for(int j=start+w;j<end;j+=W){float k[D/32],v[D/32];
  #pragma unroll
  for(int i=0;i<D/32;++i){size_t x=ko+(size_t)j*D+lane+i*32;k[i]=__half2float(K[x]);v[i]=__half2float(V[x]);}
  #pragma unroll
  for(int g=0;g<G;++g)if(g<gsize){float z=0;
   #pragma unroll
   for(int i=0;i<D/32;++i)z=fmaf(q[g][i],k[i],z);
   #pragma unroll
   for(int t=16;t;t/=2)z+=__shfl_xor_sync(0xffffffff,z,t);
   z*=scale;float nm=fmaxf(m[g],z),alpha=expf(m[g]-nm),beta=expf(z-nm);l[g]=fmaf(alpha,l[g],beta);m[g]=nm;
   #pragma unroll
   for(int i=0;i<D/32;++i)a[g][i]=fmaf(beta,v[i],alpha*a[g][i]);}
 }
 for(int g=0;g<gsize;++g){if(lane==0){pm[w][g]=m[g];pl[w][g]=l[g];}for(int i=0;i<D/32;++i)pa[w][g][lane+i*32]=a[g][i];}
 grouped_merge<D,W,G>(pm,pl,pa,M,L,A,Hq,S,gsize);
}
