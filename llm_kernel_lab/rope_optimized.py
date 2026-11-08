from __future__ import annotations

import torch

from .ops import _load_cuda_extension
  

def rope_optimized(
    input_tensor: torch.Tensor,
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
    start_pos: int = 0,
    *,
    vectorized: bool = False,
) -> torch.Tensor:
    """对连续 CUDA [B,S,H,D] 输入执行相邻元素配对的 RoPE。"""
    if type(start_pos) is not int:
        raise TypeError("start_pos must be an integer")

    if type(vectorized) is not bool:
        raise TypeError("vectorized must be a bool")

    extension = _load_cuda_extension()
    return extension.rope_optimized(
        input_tensor,
        cos_cache,
        sin_cache,
        start_pos,
        vectorized,
    )