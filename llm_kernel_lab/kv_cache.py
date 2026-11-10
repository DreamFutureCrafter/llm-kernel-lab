from __future__ import annotations

import torch

from .ops import _load_cuda_extension


def kv_cache_append_reference_(
    key_tensor: torch.Tensor,
    value_tensor: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    start_pos: int,
) -> None:
    """用两次 PyTorch copy_()，完成 K 和 V 的原地缓存写入"""
    batch_size, sequence_length = key_tensor.shape[:2]
    end_pos = start_pos + sequence_length

    key_cache[:batch_size, start_pos:end_pos].copy_(key_tensor)
    value_cache[:batch_size, start_pos:end_pos].copy_(value_tensor)


def kv_cache_append_(
    key_tensor: torch.Tensor,
    value_tensor: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    start_pos: int,
) -> None:
    """把本次的 K/V 原地写入预分配的连续 CUDA cache"""
    if type(start_pos) is not int:
        raise TypeError("start_pos must be an integer")

    extension = _load_cuda_extension()
    extension.kv_cache_append_(
        key_tensor,
        value_tensor,
        key_cache,
        value_cache,
        start_pos,
    )

def fused_rope_kv_cache_append_(
    key_tensor: torch.Tensor,
    value_tensor: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
    start_pos: int,
) -> None:
    """旋转原始 K，并将旋转后的 K 和原始 V 写入缓存"""
    if type(start_pos) is not int:
        raise TypeError("start_pos must be an integer")

    _load_cuda_extension().fused_rope_kv_cache_append_(
        key_tensor, value_tensor, key_cache, value_cache,
        cos_cache, sin_cache, start_pos,
    )