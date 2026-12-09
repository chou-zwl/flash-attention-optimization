#include <random>
#include <cstddef>
extern "C" void fill(float* q,float* k,float* v,size_t n){std::mt19937 rng(42);std::uniform_real_distribution<float> dist(-1,1);for(size_t i=0;i<n;i++){q[i]=dist(rng);k[i]=dist(rng);v[i]=dist(rng);}}
