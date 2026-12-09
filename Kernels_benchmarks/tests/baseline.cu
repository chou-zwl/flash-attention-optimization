#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include <string>
#include <stdexcept>
#define CK(x) do {auto status_=(x);if(status_!=cudaSuccess)throw std::runtime_error(std::string(#x)+": "+cudaGetErrorString(status_));}while(0)
#define BL(x) do {auto status_=(x);if(status_!=CUBLAS_STATUS_SUCCESS)throw std::runtime_error(std::string(#x)+": "+std::to_string(int(status_)));}while(0)
struct Case{int B,H,N,D;};
struct Config{int v,w;};
template<class T> struct Dev{T* p=nullptr; Dev(size_t n){CK(cudaMalloc(&p,n*sizeof(T)));} ~Dev(){cudaFree(p);} Dev(const Dev&)=delete;};
struct Event{cudaEvent_t e; Event(){CK(cudaEventCreate(&this->e));} ~Event(){cudaEventDestroy(e);}};
struct Ref{size_t offset;std::vector<double> a,b;};
// Independent stable double precision reference, two sampled query rows per head.
std::vector<double> refrow(const std::vector<float>&q,const std::vector<float>&k,const std::vector<float>&v,size_t base,int r,int N,int D){
 std::vector<double>s(N),o(D,0);double m=-INFINITY,l=0;
 for(int j=0;j<N;j++){double x=0;for(int c=0;c<D;c++)x+=double(q[base+r*D+c])*k[base+j*D+c];s[j]=x/std::sqrt(double(D));m=std::max(m,s[j]);}
 for(int j=0;j<N;j++){double p=std::exp(s[j]-m);l+=p;for(int c=0;c<D;c++)o[c]+=p*v[base+j*D+c];}for(auto&x:o)x/=l;return o;
}
struct Err{double max=0,sq=0,den=0;size_t n=0;void add(double x,double y){double e=x-y;max=std::max(max,std::abs(e));sq+=e*e;den+=y*y;n++;}double rmse(){return std::sqrt(sq/n);}double rel(){return std::sqrt(sq/std::max(den,1e-30));}};
struct Handle{cublasHandle_t h;Handle(){BL(cublasCreate(&h));BL(cublasSetMathMode(h,CUBLAS_DEFAULT_MATH));}~Handle(){cublasDestroy(h);}};
__device__ void put(float* p,int i,float x){p[i]=x;}
__device__ void put(half* p,int i,float x){p[i]=__float2half_rn(x);}
template<class T> __global__ void softmax(const float* s,T* p,int N){
 __shared__ float tmp[256]; int t=threadIdx.x; size_t base=size_t(blockIdx.x)*N;float m=-INFINITY;
 for(int j=t;j<N;j+=256)m=fmaxf(m,s[base+j]);tmp[t]=m;__syncthreads();
 for(int k=128;k;k>>=1){if(t<k)tmp[t]=fmaxf(tmp[t],tmp[t+k]);__syncthreads();}m=tmp[0];__syncthreads();float l=0;
 for(int j=t;j<N;j+=256)l+=expf(s[base+j]-m);tmp[t]=l;__syncthreads();
 for(int k=128;k;k>>=1){if(t<k)tmp[t]+=tmp[t+k];__syncthreads();}l=tmp[0];
 for(int j=t;j<N;j+=256)put(p+base,j,expf(s[base+j]-m)/l);
}
template<class T> bool run(int N,int D,bool fp16){int B=4,H=8,G=B*H;size_t count=size_t(G)*N*D,ss=size_t(G)*N*N;std::vector<float> q(count),k(count),v(count),o(count);std::vector<T> qt(count),kt(count),vt(count);std::mt19937 rng(42);std::uniform_real_distribution<float> dist(-1,1);
 for(size_t i=0;i<count;i++){q[i]=dist(rng);k[i]=dist(rng);v[i]=dist(rng);qt[i]=T(q[i]);kt[i]=T(k[i]);vt[i]=T(v[i]);if(fp16){q[i]=float(qt[i]);k[i]=float(kt[i]);v[i]=float(vt[i]);}}
 Dev<T> dq(count),dk(count),dv(count),p(ss);Dev<float> score(ss),out(count);Handle h;
 CK(cudaMemcpy(dq.p,qt.data(),count*sizeof(T),cudaMemcpyHostToDevice));CK(cudaMemcpy(dk.p,kt.data(),count*sizeof(T),cudaMemcpyHostToDevice));CK(cudaMemcpy(dv.p,vt.data(),count*sizeof(T),cudaMemcpyHostToDevice));
 float scale=1/std::sqrt(float(D)),zero=0,one=1;auto type=fp16?CUDA_R_16F:CUDA_R_32F;auto compute=fp16?CUBLAS_COMPUTE_32F:CUBLAS_COMPUTE_32F_PEDANTIC;
 auto launch=[&](){BL(cublasGemmStridedBatchedEx(h.h,CUBLAS_OP_T,CUBLAS_OP_N,N,N,D,&scale,dk.p,type,D,(long long)N*D,dq.p,type,D,(long long)N*D,&zero,score.p,CUDA_R_32F,N,(long long)N*N,G,compute,CUBLAS_GEMM_DEFAULT));softmax<<<G*N,256>>>(score.p,p.p,N);CK(cudaGetLastError());BL(cublasGemmStridedBatchedEx(h.h,CUBLAS_OP_N,CUBLAS_OP_N,D,N,N,&one,dv.p,type,D,(long long)N*D,p.p,type,N,(long long)N*N,&zero,out.p,CUDA_R_32F,D,(long long)N*D,G,compute,CUBLAS_GEMM_DEFAULT));};
 launch();CK(cudaDeviceSynchronize());CK(cudaMemcpy(o.data(),out.p,count*sizeof(float),cudaMemcpyDeviceToHost));Err e;for(int g=0;g<G;g++){size_t base=size_t(g)*N*D;for(int r:{g%N,N-1}){auto ref=refrow(q,k,v,base,r,N,D);for(int j=0;j<D;j++)e.add(o[base+r*D+j],ref[j]);}}bool pass=std::all_of(o.begin(),o.end(),[](float x){return std::isfinite(x);})&&e.max<(fp16?2e-3:1e-4)&&e.rel()<(fp16?1e-2:1e-3);
 float ms=0;int iters=0;if(pass){for(int i=0;i<3;i++)launch();CK(cudaDeviceSynchronize());Event a,b;auto timed=[&](int n){CK(cudaEventRecord(a.e));for(int i=0;i<n;i++)launch();CK(cudaEventRecord(b.e));CK(cudaEventSynchronize(b.e));float t;CK(cudaEventElapsedTime(&t,a.e,b.e));return t/n;};float pilot=timed(1);iters=std::max(3,std::min(100,int(100/std::max(pilot,.001f))));float ts[3];for(auto& t:ts)t=timed(iters);std::sort(ts,ts+3);ms=ts[1];}
 printf("4,8,%d,%d,%d,%s,%s,%.9g,%.9g,%.9g,%.6f,%.6f,%d\n",N,N,D,fp16?"cublas_fp16":"cublas_fp32",pass?"PASS":"FAIL",e.max,e.rmse(),e.rel(),ms,ms?4.0*G*N*N*D/(ms*1e9):0,iters);fflush(stdout);return pass;}
int main(){printf("B,H,N,M,d,baseline,status,max_native,rmse_native,rel_native,ms,TFLOPS,iters\n");bool ok=true;for(int d:{32,64,128})for(int n:{256,512,1024,2048,4096})for(bool h:{false,true})try{ok=(h?run<half>(n,d,true):run<float>(n,d,false))&&ok;}catch(const std::exception&e){fprintf(stderr,"N=%d d=%d fp16=%d: %s\n",n,d,h,e.what());ok=false;}return ok?0:1;}
