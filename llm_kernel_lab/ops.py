import torch
from types import ModuleType

def _load_cuda_extension()->ModuleType:     #加载当前项目编译生成的 CUDA 扩展
    try:
        from . import _C
    except ImportError as error:
        raise RuntimeError(
            "llm_kernel_lab CUDA extension is not built. "
            "Run scripts/build_extension.sh first."
        )from error
    return _C

def vector_add(input_a: torch.Tensor, input_b: torch.Tensor)->torch.Tensor:
    """
   两个连续 CUDA FP32 张量逐元素相加.
    """
    extension = _load_cuda_extension()
    return extension.vector_add(input_a, input_b)

def rowwise_softmax(input_tensor: torch.Tensor)->torch.Tensor:
    """
    沿最后一维执行 FP32 Softmax 基线实现.
    """
    extension = _load_cuda_extension()
    return extension.rowwise_softmax(input_tensor)

def rowwise_softmax_block(input_tensor: torch.Tensor)->torch.Tensor:
    """
    一个 Block 处理一行的 FP32 Softmax
    """
    extension = _load_cuda_extension()
    return extension.rowwise_softmax_block(input_tensor)

def rowwise_softmax_warp(input_tensor: torch.Tensor) -> torch.Tensor:
    """
    一个 Warp 处理一行的 FP32 Softmax.
    """
    extension = _load_cuda_extension()

    return extension.rowwise_softmax_warp(input_tensor)

def rowwise_softmax_auto(input_tensor: torch.Tensor)->torch.Tensor:
    extension = _load_cuda_extension()
    return extension.rowwise_softmax_auto(input_tensor)

def rms_norm_block(input_tensor: torch.Tensor, weight: torch.Tensor, epsilon: float = 1e-6,) -> torch.Tensor:
    """一个 Block 处理一行的 FP32/FP16/BF16 CUDA RMSNorm, FP32进行中间运算"""
    extension = _load_cuda_extension()
    return extension.rms_norm_block(input_tensor, weight, epsilon)

def rms_norm_warp(input_tensor: torch.Tensor, weight: torch.Tensor, epsilon: float = 1e-6,*, vectorized: bool = False) -> torch.Tensor:
    """一个 Warp 处理一行的 FP32/FP16/BF16 CUDA RMSNorm， 可请求向量化计算，不满足条件时回退标量版"""
    extension = _load_cuda_extension()
    return extension.rms_norm_warp(input_tensor, weight, epsilon, vectorized)