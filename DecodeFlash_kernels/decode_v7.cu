#include "decode_common.cuh"

// Warp-private tiles; direct GMEM to MMA registers.
template<int D,int W,int G=8>
__global__ void decode_group_v7(const half* Q,const half* K,const half* V,float* M,float* L,float* A,int Hq,int Hkv,int N,int S,float scale){
 int lane=threadIdx.x%32,w=threadIdx.x/32,r=lane/4,t=2*(lane%4),gs=Hq/Hkv;
 size_t qo=((size_t)blockIdx.y*Hq+blockIdx.x*gs)*D,ko=((size_t)blockIdx.y*Hkv+blockIdx.x)*N*D;
 int start=(int)((int64_t)blockIdx.z*N/S),end=(int)((int64_t)(blockIdx.z+1)*N/S);
 __shared__ float pm[W][G],pl[W][G],pa[W][G][D];
 uint32_t qb[D/16][2]; float acc[D/16][4]={};
 #pragma unroll
 for(int k=0;k<D/16;++k){int x=k*16+t;qb[k][0]=r<gs?dec_pair(Q+qo+r*D+x):0;qb[k][1]=r<gs?dec_pair(Q+qo+r*D+x+8):0;}
 float m0=-CUDART_INF_F,m1=-CUDART_INF_F,l0=0,l1=0;
 for(int j=start+16*w;j<end;j+=16*W){int valid=min(16,end-j);float s[4]={};
  #pragma unroll
  for(int k=0;k<D/16;++k){int x=k*16+t;const half* base=K+ko+(size_t)j*D;
   uint32_t a[4]={r<valid?dec_pair(base+r*D+x):0,r+8<valid?dec_pair(base+(r+8)*D+x):0,r<valid?dec_pair(base+r*D+x+8):0,r+8<valid?dec_pair(base+(r+8)*D+x+8):0};dec_mma(a,qb[k],s);}
  s[0]=(r<valid&&t<gs)?s[0]*scale:-CUDART_INF_F;
  s[1]=(r<valid&&t+1<gs)?s[1]*scale:-CUDART_INF_F;
  s[2]=(r+8<valid&&t<gs)?s[2]*scale:-CUDART_INF_F;
  s[3]=(r+8<valid&&t+1<gs)?s[3]*scale:-CUDART_INF_F;
  float mx0=fmaxf(s[0],s[2]),mx1=fmaxf(s[1],s[3]);
  #pragma unroll
  for(int delta=16;delta>=4;delta/=2){mx0=fmaxf(mx0,__shfl_xor_sync(0xffffffff,mx0,delta));mx1=fmaxf(mx1,__shfl_xor_sync(0xffffffff,mx1,delta));}
  float nm0=fmaxf(m0,mx0),nm1=fmaxf(m1,mx1);
  float a0=t<gs?expf(m0-nm0):0.f,a1=t+1<gs?expf(m1-nm1):0.f;
  float p0=(r<valid&&t<gs)?expf(s[0]-nm0):0.f,p1=(r<valid&&t+1<gs)?expf(s[1]-nm1):0.f;
  float p2=(r+8<valid&&t<gs)?expf(s[2]-nm0):0.f,p3=(r+8<valid&&t+1<gs)?expf(s[3]-nm1):0.f;
  float z0=p0+p2,z1=p1+p3;
  #pragma unroll
  for(int delta=16;delta>=4;delta/=2){z0+=__shfl_xor_sync(0xffffffff,z0,delta);z1+=__shfl_xor_sync(0xffffffff,z1,delta);}
  l0=a0*l0+z0;l1=a1*l1+z1;m0=nm0;m1=nm1;
  // Score C layout: row r/r+8, head t/t+1. PV B layout: head r, token t/t+1 and t+8/t+9.
  uint32_t lo=dec_pack(__float2half_rn(p0),__float2half_rn(p1)),hi=dec_pack(__float2half_rn(p2),__float2half_rn(p3));
  int src0=4*t+r/2,src1=4*(t+1)+r/2,shift=16*(r%2);
  uint32_t x0=__shfl_sync(0xffffffff,lo,src0),x1=__shfl_sync(0xffffffff,lo,src1);
  uint32_t y0=__shfl_sync(0xffffffff,hi,src0),y1=__shfl_sync(0xffffffff,hi,src1);
  uint32_t pb[2]={((x0>>shift)&65535u)|(((x1>>shift)&65535u)<<16),((y0>>shift)&65535u)|(((y1>>shift)&65535u)<<16)};
  #pragma unroll
  for(int d=0;d<D/16;++d){int x=d*16+r;const half* base=V+ko+(size_t)j*D;
   uint32_t a[4]={dec_pack(t<valid?base[t*D+x]:__float2half_rn(0),t+1<valid?base[(t+1)*D+x]:__float2half_rn(0)),dec_pack(t<valid?base[t*D+x+8]:__float2half_rn(0),t+1<valid?base[(t+1)*D+x+8]:__float2half_rn(0)),dec_pack(t+8<valid?base[(t+8)*D+x]:__float2half_rn(0),t+9<valid?base[(t+9)*D+x]:__float2half_rn(0)),dec_pack(t+8<valid?base[(t+8)*D+x+8]:__float2half_rn(0),t+9<valid?base[(t+9)*D+x+8]:__float2half_rn(0))};
   acc[d][0]*=a0;acc[d][1]*=a1;acc[d][2]*=a0;acc[d][3]*=a1;dec_mma(a,pb,acc[d]);}
 }
 if(r==0){if(t<gs){pm[w][t]=m0;pl[w][t]=l0;}if(t+1<gs){pm[w][t+1]=m1;pl[w][t+1]=l1;}}
 #pragma unroll
 for(int d=0;d<D/16;++d){int x=d*16+r;if(t<gs){pa[w][t][x]=acc[d][0];pa[w][t][x+8]=acc[d][2];}if(t+1<gs){pa[w][t+1][x]=acc[d][1];pa[w][t+1][x+8]=acc[d][3];}}
 grouped_merge<D,W,G>(pm,pl,pa,M,L,A,Hq,S,gs);
}
