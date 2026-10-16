import torch

from .ops import _load_cuda_extension
from .ops import rms_norm_warp
from .reference import rms_norm_reference


def fused_add_rms_norm_reference(      #参考
    input_tensor: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    正确性参考：FP32 相加 -> 输入 dtype 舍入 -> FP32 RMSNorm。
    返回顺序：output_tensor, residual_output
    """
    residual_float = input_tensor.float() + residual.float()
    residual_output = residual_float.to(input_tensor.dtype)
    output_tensor = rms_norm_reference(residual_output, weight, epsilon,)
    
    return output_tensor, residual_output


def add_rms_norm_unfused(       #采用pytorch内置函数实现加法，非融合算子
    input_tensor: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float = 1e-6,
    *,
    vectorized: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    性能对照：torch.add + Day 9 CUDA RMSNorm。
    两步计算，返回与融合接口相同的两个输出。
    """
    residual_output = torch.add(input_tensor, residual,)
    output_tensor = rms_norm_warp(residual_output,weight,epsilon,vectorized=vectorized,)

    return output_tensor, residual_output


def fused_add_rms_norm(         #融合算子
    input_tensor: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float = 1e-6,
    *,
    cache_values: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    非原地 CUDA 融合实现，仅支持 Forward。
    input_tensor、residual、weight 必须同 dtype, 不修改任何输入。
    cache_values=True 且 hidden_size <= 1024：请求缓存中间值。
    其他情况：使用重新读取输入的融合路径。
    """
    extension = _load_cuda_extension()

    output_tensor, residual_output = (
        extension.fused_add_rms_norm(
            input_tensor,
            residual,
            weight,
            epsilon,
            cache_values,
        )
    )

    return output_tensor, residual_output