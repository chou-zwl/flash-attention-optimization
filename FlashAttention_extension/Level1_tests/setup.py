from setuptools import setup
from torch.utils.cpp_extension import (
    CUDAExtension,
    BuildExtension
)
setup(
    name="flash_attention_v32",
    version="0.1.0",
    py_modules=["flash_attention"],
    ext_modules=[
        CUDAExtension(
            name="flash_attn_cuda",
            sources=[
                "csrc/binding.cpp",
                "csrc/flash_forward.cu",
                "csrc/v32.cu"
            ],
            extra_compile_args={
                "cxx": [
                    "-O3"
                ],
                "nvcc": [
                    "-O3",
                    "-lineinfo",
                    "--ptxas-options=-v"
                ]
            }
        )
    ],
    cmdclass={
        "build_ext": BuildExtension
    },
    install_requires=["torch"],
    zip_safe=False
)