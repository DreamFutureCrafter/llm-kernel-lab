from __future__ import annotations

import torch

from .ops import _load_cuda_extension


def decode_attention_online(
    query_tensor: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    valid_length: int,
    num_splits: int = 1,
) -> torch.Tensor:
    """
    单 token Decode Attention。

    num_splits=1:
        一个 block 处理一个 batch/head，直接输出结果。

    num_splits>1:
        多个 block 分担同一 head 的序列，再合并部分结果。

    当前支持：
        - 连续 CUDA Tensor
        - FP32 / FP16 / BF16
        - Q/K/V 使用相同 dtype
        - Q head 数等于 KV head 数
        - 1 <= head_dim <= 256
        - 1 <= num_splits <= min(valid_length, 32)
        - Forward only
    """
    if type(valid_length) is not int:
        raise TypeError("valid_length must be an integer")

    if type(num_splits) is not int:
        raise TypeError("num_splits must be an integer")

    return _load_cuda_extension().decode_attention_online(
        query_tensor,
        key_cache,
        value_cache,
        valid_length,
        num_splits,
    )