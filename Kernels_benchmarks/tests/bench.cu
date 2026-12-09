#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include <string>
#include <stdexcept>
#define CK(x) do {auto e=(x);if(e!=cudaSuccess)throw std::runtime_error(std::string(#x)+": "+cudaGetErrorString(e));}while(0)
#define DECL(v,T) cudaError_t run_v##v(const T*,const T*,const T*,float*,int,int,int,int,int);
DECL(11,float) DECL(19,float) DECL(27,half) DECL(31,half) DECL(32,half)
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
bool test(Case c,int stage){int B=c.B,H=c.H,N=c.N,D=c.D;size_t count=size_t(B)*H*N*D;std::vector<float> q(count),k(count),v(count),qh(count),kh(count),vh(count),o(count);std::vector<half> hq(count),hk(count),hv(count);std::mt19937 rng(42);std::uniform_real_distribution<float> dist(-1,1);
 for(size_t i=0;i<count;i++){q[i]=dist(rng);k[i]=dist(rng);v[i]=dist(rng);hq[i]=__float2half(q[i]);hk[i]=__float2half(k[i]);hv[i]=__float2half(v[i]);qh[i]=__half2float(hq[i]);kh[i]=__half2float(hk[i]);vh[i]=__half2float(hv[i]);}
 std::vector<Ref> refs;for(int h=0;h<B*H;h++){size_t base=size_t(h)*N*D;for(int r:{h%N,N-1})refs.push_back({base+size_t(r)*D,refrow(q,k,v,base,r,N,D),refrow(qh,kh,vh,base,r,N,D)});}
 Dev<float> dq(count),dk(count),dv(count),doo(count);Dev<half> dhq(count),dhk(count),dhv(count);
 #define UP(dst,src) CK(cudaMemcpy(dst.p,src.data(),count*sizeof(src[0]),cudaMemcpyHostToDevice))
 UP(dq,q);UP(dk,k);UP(dv,v);UP(dhq,hq);UP(dhk,hk);UP(dhv,hv);
 bool ok=true;for(Config cfg:std::vector<Config>{{11,0},{19,0},{27,0},{31,2},{31,4},{32,2},{32,4}}){
 auto launch=[&](){switch(cfg.v){case 11:return run_v11(dq.p,dk.p,dv.p,doo.p,B,H,N,D,0);case 19:return run_v19(dq.p,dk.p,dv.p,doo.p,B,H,N,D,0);case 27:return run_v27(dhq.p,dhk.p,dhv.p,doo.p,B,H,N,D,0);case 31:return run_v31(dhq.p,dhk.p,dhv.p,doo.p,B,H,N,D,cfg.w);default:return run_v32(dhq.p,dhk.p,dhv.p,doo.p,B,H,N,D,cfg.w);}};
 try{CK(cudaMemset(doo.p,0xff,count*sizeof(float)));CK(launch());CK(cudaDeviceSynchronize());CK(cudaMemcpy(o.data(),doo.p,count*sizeof(float),cudaMemcpyDeviceToHost));bool finite=std::all_of(o.begin(),o.end(),[](float x){return std::isfinite(x);});Err ea,eb;for(auto&r:refs)for(int j=0;j<D;j++){ea.add(o[r.offset+j],r.a[j]);eb.add(o[r.offset+j],r.b[j]);}Err& native=cfg.v==11?ea:eb;bool pass=finite&&native.max< (cfg.v==11?1e-4:2e-3)&&native.rel()< (cfg.v==11?1e-3:1e-2);ok &= pass;
 float ms=0;int iters=0;if(pass&&stage==3){for(int i=0;i<3;i++)CK(launch());CK(cudaDeviceSynchronize());Event a,b;auto timed=[&](int n){CK(cudaEventRecord(a.e));for(int i=0;i<n;i++)CK(launch());CK(cudaEventRecord(b.e));CK(cudaEventSynchronize(b.e));float t;CK(cudaEventElapsedTime(&t,a.e,b.e));return t/n;};float pilot=timed(1);iters=std::max(3,std::min(100,int(100/std::max(pilot,0.001f))));float times[3];for(auto&t:times)t=timed(iters);std::sort(times,times+3);ms=times[1];}
 printf("%d,%d,%d,%d,%d,%d,%d,%s,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.6f,%.6f,%d\n",B,H,N,N,D,cfg.v,cfg.w,pass?"PASS":"FAIL",ea.max,ea.rmse(),ea.rel(),eb.max,eb.rmse(),eb.rel(),ms,ms>0?4.0*B*H*N*N*D/(ms*1e9):0,iters);fflush(stdout);
 }catch(const std::exception&e){fprintf(stderr,"V%d-%d B%d H%d N%d D%d: %s\n",cfg.v,cfg.w,B,H,N,D,e.what());printf("%d,%d,%d,%d,%d,%d,%d,ERROR,,,,,,,,,\n",B,H,N,N,D,cfg.v,cfg.w);ok=false;}}
 return ok;}
int main(int argc,char**argv){try{int stage=argc>1?std::atoi(argv[1]):1; if(stage<1||stage>3)throw std::runtime_error("stage must be 1,2,3");cudaDeviceProp p;CK(cudaGetDeviceProperties(&p,0));fprintf(stderr,"GPU=%s SM=%d.%d optin_smem=%zu\n",p.name,p.major,p.minor,p.sharedMemPerBlockOptin);printf("B,H,N,M,d,version,warps,status,max_A,rmse_A,rel_A,max_B,rmse_B,rel_B,ms,TFLOPS,iters\n");std::vector<Case> cases;if(stage==1){cases={{1,1,4096,64},{2,3,256,64}};for(int n:{256,512,1024,2048,4096})cases.push_back({4,8,n,64});}else if(stage==2){for(int d:{32,64,128})for(int n:{256,1024,4096})cases.push_back({2,3,n,d});}else{for(int d:{32,64,128})for(int n:{256,512,1024,2048,4096})cases.push_back({4,8,n,d});}bool ok=true;for(auto c:cases)ok=test(c,stage)&&ok;return ok?0:1;}catch(const std::exception&e){fprintf(stderr,"%s\n",e.what());return 1;}}
