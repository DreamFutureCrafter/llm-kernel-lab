#include <torch/extension.h>

#include <cstdint>

#include "ops.h"
/*
输入检查
*/

at::Tensor rope_cuda(
    const at::Tensor& input_tensor,
    const at::Tensor& cos_cache,
    const at::Tensor& sin_cache,
    int64_t start_pos
);


at::Tensor rope(
    const at::Tensor& input_tensor,
    const at::Tensor& cos_cache,
    const at::Tensor& sin_cache,
    int64_t start_pos
) {
    TORCH_CHECK(
        input_tensor.is_cuda(),
        "input_tensor must be a CUDA tensor"
    );

    TORCH_CHECK(
        input_tensor.dim() == 4,
        "input_tensor must be four-dimensional"
    );

    TORCH_CHECK(
        input_tensor.scalar_type() == at::kFloat,
        "input_tensor must use float32"
    );

    TORCH_CHECK(
        input_tensor.is_contiguous(),
        "input_tensor must be contiguous"
    );

    const int64_t sequence_length = input_tensor.size(1);
    const int64_t num_heads = input_tensor.size(2);
    const int64_t head_dim = input_tensor.size(3);

    TORCH_CHECK(
        num_heads > 0,
        "num_heads must be positive"
    );

    TORCH_CHECK(
        head_dim > 0 && head_dim % 2 == 0,
        "head_dim must be positive and even"
    );

    TORCH_CHECK(
        cos_cache.is_cuda() && sin_cache.is_cuda(),
        "cos_cache and sin_cache must be CUDA tensors"
    );

    TORCH_CHECK(
        cos_cache.device() == input_tensor.device() &&
        sin_cache.device() == input_tensor.device(),
        "all tensors must be on the same device"
    );

    TORCH_CHECK(
        cos_cache.scalar_type() == at::kFloat &&
        sin_cache.scalar_type() == at::kFloat,
        "cos_cache and sin_cache must use float32"
    );

    TORCH_CHECK(
        cos_cache.is_contiguous() && sin_cache.is_contiguous(),
        "cos_cache and sin_cache must be contiguous"
    );

    TORCH_CHECK(
        cos_cache.dim() == 2 && sin_cache.dim() == 2,
        "cos_cache and sin_cache must be 2D"
    );

    TORCH_CHECK(
        cos_cache.sizes() == sin_cache.sizes(),
        "cos_cache and sin_cache must have the same shape"
    );

    TORCH_CHECK(
        cos_cache.size(1) == head_dim / 2,
        "cache width must equal head_dim / 2"
    );

    TORCH_CHECK(
        !input_tensor.requires_grad() &&
        !cos_cache.requires_grad() &&
        !sin_cache.requires_grad(),
        "rope is forward-only"
    );

    const int64_t max_positions = cos_cache.size(0);

    TORCH_CHECK(
        start_pos >= 0 && start_pos <= max_positions,
        "start_pos is outside cache capacity"
    );

    // 使用减法进行范围检查，避免 start_pos + length 溢出。
    TORCH_CHECK(
        sequence_length <= max_positions - start_pos,
        "requested positions exceed cache capacity"
    );

    return rope_cuda(
        input_tensor,
        cos_cache,
        sin_cache,
        start_pos
    );
}