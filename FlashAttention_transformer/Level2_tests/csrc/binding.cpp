#include<torch/extension.h>
at::Tensor flash_forward(at::Tensor q,at::Tensor k,at::Tensor v,int64_t warps,bool causal);
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){
    m.def("attention",&flash_forward,"FlashAttention V32 forward",
          pybind11::arg("q"),
          pybind11::arg("k"),
          pybind11::arg("v"),
          pybind11::arg("warps")=4,
          pybind11::arg("causal") = false);
}