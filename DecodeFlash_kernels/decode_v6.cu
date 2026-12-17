// Requires decode_v5.cu (grouped_merge). Warp-private 16-token tiles.
__device__ __forceinline__ uint32_t dec_pack(half a,half b){return (uint32_t)__half_as_ushort(a)|((uint32_t)__half_as_ushort(b)<<16);}
__device__ __forceinline__ void dec_mma(const uint32_t* a,const uint32_t* b,float* c){
 asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
 :"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]));
}
template<int D,int W,int G=8>
__global__ void decode_group_v6(const half* Q,const half* K,const half* V,float* M,float* L,float* A,int Hq,int Hkv,int N,int S,float scale){
 int lane=threadIdx.x%32,w=threadIdx.x/32,r=lane/4,t=2*(lane%4),gs=Hq/Hkv;
 size_t qo=((size_t)blockIdx.y*Hq+blockIdx.x*gs)*D,ko=((size_t)blockIdx.y*Hkv+blockIdx.x)*N*D;
 int start=(int)((int64_t)blockIdx.z*N/S),end=(int)((int64_t)(blockIdx.z+1)*N/S);
 __shared__ half kh[W][16][D],vh[W][16][D],p[W][16][8];
 __shared__ float score[W][16][8],alpha[W][8],pm[W][G],pl[W][G],pa[W][G][D];
 uint32_t qb[D/16][2]; float acc[D/16][4]={};
 half zero=__float2half_rn(0.f);
 #pragma unroll
 for(int k=0;k<D/16;++k){int x=k*16+t;qb[k][0]=r<gs?dec_pack(Q[qo+r*D+x],Q[qo+r*D+x+1]):0;qb[k][1]=r<gs?dec_pack(Q[qo+r*D+x+8],Q[qo+r*D+x+9]):0;}
 float m=-CUDART_INF_F,l=0;
 for(int j=start+16*w;j<end;j+=16*W){int valid=min(16,end-j);
  for(int x=lane;x<16*D;x+=32){int row=x/D,col=x%D;size_t ix=ko+(size_t)(j+row)*D+col;kh[w][row][col]=row<valid?K[ix]:zero;vh[w][row][col]=row<valid?V[ix]:zero;}
  __syncwarp();float s[4]={};
  #pragma unroll
  for(int k=0;k<D/16;++k){int x=k*16+t;uint32_t a[4]={dec_pack(kh[w][r][x],kh[w][r][x+1]),dec_pack(kh[w][r+8][x],kh[w][r+8][x+1]),dec_pack(kh[w][r][x+8],kh[w][r][x+9]),dec_pack(kh[w][r+8][x+8],kh[w][r+8][x+9])};dec_mma(a,qb[k],s);}
  score[w][r][t]=s[0]*scale;score[w][r][t+1]=s[1]*scale;score[w][r+8][t]=s[2]*scale;score[w][r+8][t+1]=s[3]*scale;
  __syncwarp();
  if(lane<8){float a=0;if(lane<gs){float nm=m;for(int x=0;x<valid;++x)nm=fmaxf(nm,score[w][x][lane]);a=expf(m-nm);l*=a;m=nm;}
   alpha[w][lane]=a;
   for(int x=0;x<16;++x){float z=(lane<gs&&x<valid)?expf(score[w][x][lane]-m):0.f;p[w][x][lane]=__float2half_rn(z);l+=z;}}
  __syncwarp();
  uint32_t pb[2]={dec_pack(p[w][t][r],p[w][t+1][r]),dec_pack(p[w][t+8][r],p[w][t+9][r])};
  #pragma unroll
  for(int d=0;d<D/16;++d){int x=d*16+r;uint32_t a[4]={dec_pack(vh[w][t][x],vh[w][t+1][x]),dec_pack(vh[w][t][x+8],vh[w][t+1][x+8]),dec_pack(vh[w][t+8][x],vh[w][t+9][x]),dec_pack(vh[w][t+8][x+8],vh[w][t+9][x+8])};acc[d][0]*=alpha[w][t];acc[d][1]*=alpha[w][t+1];acc[d][2]*=alpha[w][t];acc[d][3]*=alpha[w][t+1];dec_mma(a,pb,acc[d]);}
  __syncwarp();
 }
 if(lane<gs){pm[w][lane]=m;pl[w][lane]=l;}
 #pragma unroll
 for(int d=0;d<D/16;++d){int x=d*16+r;if(t<gs){pa[w][t][x]=acc[d][0];pa[w][t][x+8]=acc[d][2];}if(t+1<gs){pa[w][t+1][x]=acc[d][1];pa[w][t+1][x+8]=acc[d][3];}}
 grouped_merge<D,W,G>(pm,pl,pa,M,L,A,Hq,S,gs);
}
