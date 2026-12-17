#include <torch/extension.h>

torch::Tensor decode_forward(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    int64_t warps,
    int64_t splits,
    double scale
);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "decode_forward",
        &decode_forward,
        "V11 Decode Attention Forward",
        pybind11::arg("q"),
        pybind11::arg("k"),
        pybind11::arg("v"),
        pybind11::arg("warps"),
        pybind11::arg("splits"),
        pybind11::arg("scale")
    );
}