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
    Add two contiguous CUDA FP32 tensors element by element.
    The operation is implemented by the llm_kernel_lab CUDAextension rather than torch.add.
    """
    extension = _load_cuda_extension()
    return extension.vector_add(input_a, input_b)

def rowwise_softmax(input_tensor: torch.Tensor)->torch.Tensor:
    """
    Compute numerically stable Softmax over the final dimension.
    The current CUDA baseline supports contiguous CUDA tensorswith the torch.float32 dtype.
    """
    extension = _load_cuda_extension()
    return extension.rowwise_softmax(input_tensor)

def rowwise_softmax_block(input_tensor: torch.Tensor)->torch.Tensor:
    """
    Compute numerically stable Softmax over the final dimension.
    This function calls the Day 5 block-per-row CUDA implementation using Shared Memory Reduction.
    """
    extension = _load_cuda_extension()
    return extension.rowwise_softmax_block(input_tensor)

def rowwise_softmax_warp(input_tensor: torch.Tensor) -> torch.Tensor:
    """
    Call the Day 6 warp-per-row CUDA Softmax implementation.
    """
    extension = _load_cuda_extension()

    return extension.rowwise_softmax_warp(input_tensor)

def rowwise_softmax_auto(input_tensor: torch.Tensor)->torch.Tensor:
    extension = _load_cuda_extension()
    return extension.rowwise_softmax_auto(input_tensor)

def rms_norm_block(input_tensor: torch.Tensor, weight: torch.Tensor, epsilon: float = 1e-6,) -> torch.Tensor:
    """一个 Block 处理一行的 FP32 CUDA RMSNorm"""
    extension = _load_cuda_extension()
    return extension.rms_norm_block(input_tensor, weight, epsilon)

def rms_norm_warp(input_tensor: torch.Tensor, weight: torch.Tensor, epsilon: float = 1e-6,) -> torch.Tensor:
    """一个 Warp 处理一行的 FP32 CUDA RMSNorm"""
    extension = _load_cuda_extension()
    return extension.rms_norm_warp(input_tensor, weight, epsilon)