from __future__ import annotations

import torch

from .decode_attention import decode_attention_reference
from .ops import _load_cuda_extension


def decode_attention_gqa(
    query_tensor: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    valid_lengths: torch.Tensor,
    num_splits: int = 1,
) -> torch.Tensor:
    """连续 KV Cache 上的单 token GQA，支持每请求不同有效长度。"""
    if not isinstance(valid_lengths, torch.Tensor):
        raise TypeError("valid_lengths must be a Tensor")

    if type(num_splits) is not int:
        raise TypeError("num_splits must be an integer")

    return _load_cuda_extension().decode_attention_gqa(
        query_tensor,
        key_cache,
        value_cache,
        valid_lengths,
        num_splits,
    )


def decode_attention_gqa_reference(
    query_tensor: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    valid_lengths: torch.Tensor,
) -> torch.Tensor:
    """合法输入上的独立参考;每个请求单独截取有效前缀"""
    if query_tensor.size(0) == 0:
        return torch.empty_like(query_tensor)

    num_query_heads = query_tensor.size(2)
    num_kv_heads = key_cache.size(2)
    group_size = num_query_heads // num_kv_heads

    outputs = []

    for batch_index, valid_length in enumerate(valid_lengths.tolist()):
        query = query_tensor[batch_index : batch_index + 1]

        keys = key_cache[
            batch_index : batch_index + 1, :valid_length
        ]
        values = value_cache[
            batch_index : batch_index + 1, :valid_length
        ]

        expanded_keys = keys.repeat_interleave(group_size, dim=2)
        expanded_values = values.repeat_interleave(group_size, dim=2)

        output = decode_attention_reference(
            query,
            expanded_keys,
            expanded_values,
            valid_length,
        )
        outputs.append(output)

    return torch.cat(outputs, dim=0)