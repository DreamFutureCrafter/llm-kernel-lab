from __future__ import annotations

import ctypes
import math

import torch
import triton
import triton.language as tl


# 当前项目版本的支持范围，不代表 Triton 的硬件上限。
MAX_TRITON_RMSNORM_HIDDEN_SIZE = 8192

SUPPORTED_DTYPES = (
    torch.float32,
    torch.float16,
    torch.bfloat16,
)


@triton.jit
def _rms_norm_triton_kernel(
    input_pointer,
    residual_pointer,
    weight_pointer,
    output_pointer,
    residual_output_pointer,
    HIDDEN_SIZE: tl.constexpr,
    EPSILON: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    FUSE_RESIDUAL: tl.constexpr,
):
    """
    一个 Triton Program 处理一行。
    FUSE_RESIDUAL=False：单独 RMSNorm。
    FUSE_RESIDUAL=True：Residual Add + RMSNorm，相加后先转换回输入 dtype，再进行 FP32 归一化。
    """
    row_index = tl.program_id(axis=0)

    column_offsets = tl.arange(0, BLOCK_SIZE)
    valid_mask = column_offsets < HIDDEN_SIZE

    # 使用 64 位行偏移，避免较大张量的地址偏移发生 int32 溢出。
    row_start = row_index.to(tl.int64) * HIDDEN_SIZE
    element_offsets = row_start + column_offsets

    input_values = tl.load(
        input_pointer + element_offsets,
        mask=valid_mask,
        other=0.0,
    ).to(tl.float32)

    if FUSE_RESIDUAL:
        residual_values = tl.load(
            residual_pointer + element_offsets,
            mask=valid_mask,
            other=0.0,
        ).to(tl.float32)

        residual_sum = input_values + residual_values
        # 先舍入到输入 dtype。
        stored_residual = residual_sum.to(input_pointer.dtype.element_ty)
        # RMSNorm 使用的是舍入后再转回 FP32 的数值。
        row_values = stored_residual.to(tl.float32)

        tl.store(
            residual_output_pointer + element_offsets,
            stored_residual,
            mask=valid_mask,
        )
    else:
        row_values = input_values

    square_sum = tl.sum(row_values * row_values, axis=0,)

    mean_square = square_sum / HIDDEN_SIZE
    inverse_rms = tl.rsqrt(mean_square + EPSILON)

    weight_values = tl.load(
        weight_pointer + column_offsets,
        mask=valid_mask,
        other=0.0,
    ).to(tl.float32)

    normalized_values = row_values * inverse_rms
    output_values = normalized_values * weight_values

    tl.store(
        output_pointer + element_offsets,
        output_values.to(output_pointer.dtype.element_ty),
        mask=valid_mask,
    )


def _check_rmsnorm_inputs(
    input_tensor: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
    num_warps: int,
    residual: torch.Tensor | None,
) -> float:
    """
    两种公开接口共用的输入检查
    返回转换为 FP32 后的 epsilon，与 CUDA Launcher 接收 float epsilon 的规则对齐。
    """
    if not input_tensor.is_cuda:
        raise RuntimeError("input_tensor must be a CUDA tensor")
    if input_tensor.ndim < 1:
        raise RuntimeError("input_tensor must have at least one dimension")
    if input_tensor.dtype not in SUPPORTED_DTYPES:
        raise RuntimeError("input_tensor must use float32, float16 or bfloat16")
    if not input_tensor.is_contiguous():
        raise RuntimeError("input_tensor must be contiguous")

    hidden_size = input_tensor.shape[-1]

    if hidden_size <= 0:
        raise RuntimeError("hidden size must be positive")
    if hidden_size > MAX_TRITON_RMSNORM_HIDDEN_SIZE:
        raise RuntimeError("hidden size exceeds the current Triton RMSNorm limit")

    tensors_to_check = [("weight", weight)]

    if residual is not None:
        tensors_to_check.append(("residual", residual))

    for tensor_name, tensor in tensors_to_check:
        if not tensor.is_cuda:
            raise RuntimeError(f"{tensor_name} must be a CUDA tensor")
        if tensor.device != input_tensor.device:
            raise RuntimeError(f"{tensor_name} must be on the same device as input_tensor")
        if tensor.dtype != input_tensor.dtype:
            raise RuntimeError(f"{tensor_name} must have the same dtype as input_tensor")

        if not tensor.is_contiguous():
            raise RuntimeError(f"{tensor_name} must be contiguous")

    if weight.ndim != 1 or weight.numel() != hidden_size:
        raise RuntimeError("weight must be one-dimensional and match hidden size")
    if residual is not None:
        if residual.shape != input_tensor.shape:
            raise RuntimeError("residual and input_tensor must have the same shape")

    all_tensors = [input_tensor, weight]

    if residual is not None:
        all_tensors.append(residual)
    if any(tensor.requires_grad for tensor in all_tensors):
        raise RuntimeError("this implementation is forward-only")
    if type(num_warps) is not int or num_warps not in (1, 2, 4, 8):
        raise RuntimeError("num_warps must be one of 1, 2, 4 or 8")

    epsilon_value = float(epsilon)

    if not math.isfinite(epsilon_value) or epsilon_value <= 0.0:
        raise RuntimeError("epsilon must be finite and positive")

    epsilon_fp32 = ctypes.c_float(epsilon_value).value

    if not math.isfinite(epsilon_fp32) or epsilon_fp32 <= 0.0:
        raise RuntimeError("epsilon must remain finite and positive in float32")
    
    return epsilon_fp32


def _launch_rms_norm_triton(
    input_tensor: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
    num_warps: int,
    residual: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    epsilon_fp32 = _check_rmsnorm_inputs(
        input_tensor,
        weight,
        epsilon,
        num_warps,
        residual,
    )

    hidden_size = input_tensor.shape[-1]
    num_rows = input_tensor.numel() // hidden_size
    fuse_residual = residual is not None

    with torch.cuda.device(input_tensor.device):
        output_tensor = torch.empty_like(input_tensor)

        if fuse_residual:
            residual_output = torch.empty_like(input_tensor)
            residual_argument = residual
        else:
            # 非融合编译分支不会读取或写入这两个占位参数。
            residual_output = output_tensor
            residual_argument = input_tensor

        if num_rows == 0:
            return output_tensor, residual_output

        block_size = triton.next_power_of_2(hidden_size)

        _rms_norm_triton_kernel[(num_rows,)](
            input_tensor,
            residual_argument,
            weight,
            output_tensor,
            residual_output,
            HIDDEN_SIZE=hidden_size,
            EPSILON=epsilon_fp32,
            BLOCK_SIZE=block_size,
            FUSE_RESIDUAL=fuse_residual,
            num_warps=num_warps,
        )

    return output_tensor, residual_output


def rms_norm_triton(
    input_tensor: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float = 1e-6,
    *,
    num_warps: int = 4,
) -> torch.Tensor:
    """
    Triton RMSNorm，沿最后一维归一化。

    支持：
    - contiguous CUDA Tensor
    - FP32 / FP16 / BF16
    - 输入与 weight 同 dtype
    - 1 <= hidden_size <= 8192
    - Forward only

    num_warps=4 是实验默认值，不代表所有形状的最优配置。
    """
    output_tensor, _ = _launch_rms_norm_triton(
        input_tensor,
        weight,
        epsilon,
        num_warps,
        residual=None,
    )

    return output_tensor


def fused_add_rms_norm_triton(
    input_tensor: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float = 1e-6,
    *,
    num_warps: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    非原地 Residual Add + RMSNorm。

    数值规则：
        FP32 相加
        -> 输入 dtype 舍入
        -> FP32 RMSNorm
        -> 输入 dtype 输出

    返回：
        output_tensor, residual_output
    """
    if not isinstance(residual, torch.Tensor):
        raise RuntimeError("residual must be a Tensor")
    
    return _launch_rms_norm_triton(input_tensor,weight,epsilon,num_warps,residual=residual)