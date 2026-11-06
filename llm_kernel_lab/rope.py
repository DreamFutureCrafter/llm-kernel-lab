from __future__ import annotations
import math
import torch
from .ops import _load_cuda_extension
'''
建离线cos、sin表
建参考rope
建立调用rope函数接口
'''

def build_rope_cache(
    max_positions: int,
    head_dim: int,
    *,
    theta: float = 500000.0,
    device: torch.device | str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    构建 RoPE 的 FP32 cos/sin 表。
    返回形状：[max_positions, head_dim // 2]
    表在 CPU 上生成，再移动到目标设备。应在计时区域之外调用（避免把三角函数计算算进算子耗时）。
    """
    # 严格检查 max_positions 必须是正整数
    if type(max_positions) is not int or max_positions <= 0:
        raise ValueError("max_positions must be a positive integer")
    # head_dim 必须是正偶数，因为 RoPE 是两两配对的
    if (type(head_dim) is not int or head_dim <= 0 or head_dim % 2 != 0):
        raise ValueError("head_dim must be a positive even integer")

    theta_value = float(theta)

    # 检查 theta 是否在合法的 FP32 范围内
    if (
        not math.isfinite(theta_value)
        or theta_value <= 0.0
        or theta_value > torch.finfo(torch.float32).max
    ):
        raise ValueError("theta must be finite, positive and representable in FP32")

    # 生成维度配对索引: [0, 1, 2, ..., (head_dim/2 - 1)]
    # 用于计算每个二维平面的旋转频率
    pair_indices = torch.arange(head_dim // 2, dtype=torch.float32, device="cpu",)

    # 计算逆频率: theta ^ (-2i / head_dim)
    # 低维度 i 频率高，高维度 i 频率低
    inverse_frequencies = torch.pow(theta_value, -2.0 * pair_indices / head_dim)

    # 生成绝对位置索引: [0, 1, 2, ..., max_positions-1]
    positions = torch.arange(max_positions,dtype=torch.float32,device="cpu")

    # 使用外积直接计算所有位置和所有频率的夹角矩阵
    # 形状: [max_positions, head_dim // 2]
    angles = torch.outer(positions, inverse_frequencies)

    # 在 CPU 上计算三角函数，然后转成连续内存并放到目标设备（如 GPU）
    cos_cache = torch.cos(angles).to(device=device).contiguous()
    sin_cache = torch.sin(angles).to(device=device).contiguous()

    return cos_cache, sin_cache


def rope_reference(
    input_tensor: torch.Tensor,
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
    start_pos: int = 0,
) -> torch.Tensor:
    """
    PyTorch FP32 RoPE 参考实现。

    输入布局：[batch_size, sequence_length, num_heads, head_dim]
    相邻元素配对：(0, 1), (2, 3), ...
    """
    if input_tensor.ndim != 4:
        raise RuntimeError("input_tensor must be four-dimensional")

    batch_size, sequence_length, num_heads, head_dim = (
        input_tensor.shape
    )

    if num_heads <= 0:
        raise RuntimeError("num_heads must be positive")

    if head_dim <= 0 or head_dim % 2 != 0:
        raise RuntimeError("head_dim must be positive and even")

    # 统一的输入合法性检查：dtype、device、contiguous、requires_grad
    for tensor_name, tensor in (
        ("input_tensor", input_tensor),
        ("cos_cache", cos_cache),
        ("sin_cache", sin_cache),
    ):
        if tensor.dtype != torch.float32:
            raise RuntimeError(
                f"{tensor_name} must use torch.float32"
            )

        if tensor.device != input_tensor.device:
            raise RuntimeError(
                f"{tensor_name} must be on the same device "
                "as input_tensor"
            )

        if not tensor.is_contiguous():
            raise RuntimeError(
                f"{tensor_name} must be contiguous"
            )

        if tensor.requires_grad:
            raise RuntimeError("rope_reference is forward-only")

    if cos_cache.ndim != 2 or sin_cache.ndim != 2:
        raise RuntimeError("cos_cache and sin_cache must be 2D")

    if cos_cache.shape != sin_cache.shape:
        raise RuntimeError(
            "cos_cache and sin_cache must have the same shape"
        )

    if cos_cache.shape[1] != head_dim // 2:
        raise RuntimeError(
            "cache width must equal head_dim // 2"
        )

    if type(start_pos) is not int or start_pos < 0:
        raise RuntimeError("start_pos must be a nonnegative integer")

    max_positions = cos_cache.shape[0]

    # 检查请求的位置范围是否超过了 cos/sin 表的最大容量
    if (
        start_pos > max_positions
        or sequence_length > max_positions - start_pos
    ):
        raise RuntimeError("requested positions exceed cache capacity")

    output_tensor = torch.empty_like(input_tensor)

    if input_tensor.numel() == 0:
        return output_tensor

    position_end = start_pos + sequence_length

    # 截取当前序列所需的 cos/sin 数据，并变形为 [1, S, 1, D/2] 以便利用广播机制
    cos_values = cos_cache[start_pos:position_end].view(
        1, sequence_length, 1, head_dim // 2
    )
    sin_values = sin_cache[start_pos:position_end].view(
        1, sequence_length, 1, head_dim // 2
    )

    # 使用步长为 2 的切片，分离出偶数列和奇数列（即相邻元素配对）
    even_values = input_tensor[..., 0::2]
    odd_values = input_tensor[..., 1::2]

    # 应用二维旋转公式：y_even = x_even*cos - x_odd*sin
    output_tensor[..., 0::2] = (
        even_values * cos_values - odd_values * sin_values
    )
    
    # 应用二维旋转公式：y_odd = x_even*sin + x_odd*cos
    output_tensor[..., 1::2] = (
        even_values * sin_values + odd_values * cos_values
    )

    return output_tensor


def rope(
    input_tensor: torch.Tensor,
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
    start_pos: int = 0,
) -> torch.Tensor:
    """
    CUDA FP32 RoPE 基础实现入口。
    
    前置条件：
        输入: contiguous CUDA FP32 [B, S, H, D]
        Cache: 同设备 contiguous FP32 [P, D/2]
    """
    if type(start_pos) is not int:
        raise TypeError("start_pos must be an integer")

    # 加载编译好的 C++ 扩展
    extension = _load_cuda_extension()

    # 转发给 C++ 层做精细校验并启动 CUDA Kernel
    return extension.rope(
        input_tensor,
        cos_cache,
        sin_cache,
        start_pos,
    )