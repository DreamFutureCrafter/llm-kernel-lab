from __future__ import annotations

import math
import torch

from .ops import _load_cuda_extension


def decode_attention_reference(
    query_tensor: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    valid_length: int,
) -> torch.Tensor:
    """合法输入上的 eager 参考。Q 为 [B,1,H,D]，cache 为 [Bmax,C,H,D]。"""
    batch_size = query_tensor.size(0)   #第一维大小b
    head_dim = query_tensor.size(-1)    #倒数第一维dim

    query_float = query_tensor.float()
    keys = key_cache[:batch_size, :valid_length].float()
    values = value_cache[:batch_size, :valid_length].float()

    # [B,1,H,D] 与 [B,L,H,D] 广播，沿 D 点积。
    scores = (query_float * keys).sum(dim=-1) / math.sqrt(head_dim) #广播相乘+沿特征维求和 代替 转置matmul
    probabilities = torch.softmax(scores, dim=1)

    output_tensor = (probabilities.unsqueeze(-1) * values).sum(
        dim=1, keepdim=True
    )
    return output_tensor.to(query_tensor.dtype)


def decode_attention_baseline(
    query_tensor: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    valid_length: int,
) -> torch.Tensor:
    """使用已有的有效 K/V 前缀，计算一个当前 token 的 Attention。"""
    if type(valid_length) is not int:
        raise TypeError("valid_length must be an integer")

    return _load_cuda_extension().decode_attention_baseline(
        query_tensor, key_cache, value_cache, valid_length
    )