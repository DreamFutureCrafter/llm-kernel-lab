from setuptools import find_packages
from setuptools import setup

from torch.utils.cpp_extension import BuildExtension
from torch.utils.cpp_extension import CUDAExtension

setup(
    packages=find_packages(),       #哪些包需要安装，含有__init__.py的目录就是一个python包
    ext_modules=[                   #项目里有哪些需要编译的扩展模块
        CUDAExtension(
            name="llm_kernel_lab._C",
            sources=[
                "csrc/bindings.cpp",
                "csrc/vector_add.cpp",
                "csrc/vector_add_kernel.cu",
                "csrc/softmax_kernel.cu",
                "csrc/softmax.cpp",
                "csrc/rmsnorm.cpp",
                "csrc/rmsnorm_kernel.cu",
                "csrc/fused_rmsnorm.cpp",
                "csrc/fused_rmsnorm_kernel.cu",
                "csrc/rope.cpp",
                "csrc/rope_kernel.cu",
                "csrc/rope_optimized.cpp",
                "csrc/rope_optimized_kernel.cu",
                "csrc/kv_cache.cpp",
                "csrc/kv_cache_kernel.cu",
                "csrc/fused_rope_kv_cache_kernel.cu",
                "csrc/decode_attention.cpp",
                "csrc/decode_attention_kernel.cu",
                "csrc/decode_attention_online.cpp",
                "csrc/decode_attention_online_kernel.cu",
            ],
            extra_compile_args = {
                "cxx":["-O3", "-std=c++17",],
                "nvcc":["-O3", "-std=c++17", "-lineinfo",]
            },
        ),
    ],
    cmdclass={
        "build_ext": BuildExtension.with_options(use_ninja = True)
    }
)