from __future__ import annotations

import torch
import triton
import triton.language as tl

MAX_TRITON_SOFTMAX_COLUMNS = 65_536

@triton.jit
def _rowwise_softmax_triton_kernel(output_pointer, input_pointer, num_columns, BLOCK_SIZE: tl.constexpr):
    """
    一个 Triton Program 处理一行。
    BLOCK_SIZE 是不小于 num_columns 的最小 2 的幂。
    超出真实列数的位置通过 mask 屏蔽。
    """
    row_index = tl.program_id(axis=0)
    column_offsets = tl.arange(0, BLOCK_SIZE)
    valid_mask = column_offsets < num_columns
    row_start = row_index * num_columns

    input_pointers = input_pointer + row_start + column_offsets

    row_values = tl.load(input_pointers,mask=valid_mask,other=-float("inf"))
    row_max = tl.max(row_values, axis=0,)

    shifted_values = row_values - row_max
    
    exponential_values = tl.exp(shifted_values)
    exponential_sum = tl.sum(exponential_values,axis=0,)

    output_values = exponential_values/ exponential_sum

    output_pointers = output_pointer + row_start + column_offsets

    tl.store(output_pointers, output_values, mask=valid_mask,)


def _check_triton_softmax_input(input_tensor: torch.Tensor) -> None:
    """
    Triton Softmax 的 Python 侧输入检查。
    """
    if not input_tensor.is_cuda:
        raise RuntimeError("input_tensor must be a CUDA tensor")
    if input_tensor.dim() < 1:
        raise RuntimeError("input_tensor must have at least one dimension")
    if input_tensor.dtype != torch.float32:
        raise RuntimeError("input_tensor must use torch.float32")
    if not input_tensor.is_contiguous():
        raise RuntimeError("input_tensor must be contiguous")


def rowwise_softmax_triton(input_tensor: torch.Tensor) -> torch.Tensor:
    """
    使用 Triton 实现最后一维上的稳定 Softmax。

    当前项目版本面向推理实验，仅支持：
    - CUDA Tensor
    - torch.float32
    - contiguous Tensor
    - 最后一维不超过 65536
    """
    _check_triton_softmax_input(input_tensor)

    output_tensor = torch.empty_like(input_tensor)

    if input_tensor.numel() == 0:
        return output_tensor

    num_columns = input_tensor.size(-1)

    if num_columns > MAX_TRITON_SOFTMAX_COLUMNS:
        raise RuntimeError(
            "Triton Softmax currently supports at most "
            f"{MAX_TRITON_SOFTMAX_COLUMNS} columns"
        )

    num_rows = (input_tensor.numel()// num_columns)

    block_size = triton.next_power_of_2(num_columns)

  # 较短行使用 4 个 Warp，较长行使用 8 个 Warp。
    num_warps = (4 if block_size <= 2048 else 8)

    grid = (num_rows,)

    _rowwise_softmax_triton_kernel[grid](
        output_tensor,
        input_tensor,
        num_columns,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
    )

    return output_tensor