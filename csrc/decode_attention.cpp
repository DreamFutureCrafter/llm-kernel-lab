#include <torch/extension.h>
#include <cstdint>

#include "ops.h"


at::Tensor decode_attention_baseline_cuda(
    const at::Tensor& query_tensor,
    const at::Tensor& key_cache,
    const at::Tensor& value_cache,
    int64_t valid_length
);


at::Tensor decode_attention_baseline(
    const at::Tensor& query_tensor,
    const at::Tensor& key_cache,
    const at::Tensor& value_cache,
    int64_t valid_length
) {
    const auto dtype = query_tensor.scalar_type();
    TORCH_CHECK(
        dtype == at::kFloat || dtype == at::kHalf || dtype == at::kBFloat16,
        "query_tensor must use float32, float16 or bfloat16"
    );

    for (const auto& tensor : {query_tensor, key_cache, value_cache}) {
        TORCH_CHECK(tensor.is_cuda(), "all tensors must be CUDA tensors");
        TORCH_CHECK(tensor.device() == query_tensor.device(), "device mismatch");
        TORCH_CHECK(tensor.scalar_type() == dtype, "dtype mismatch");
        TORCH_CHECK(tensor.dim() == 4, "all tensors must be four-dimensional");
        TORCH_CHECK(
            tensor.layout() == at::kStrided &&
            tensor.is_contiguous() && !tensor.is_neg(),
            "ordinary contiguous strided tensors are required"
        );
        TORCH_CHECK(!tensor.requires_grad(), "decode attention is forward-only");
    }

    TORCH_CHECK(query_tensor.size(1) == 1, "query sequence length must be 1");
    TORCH_CHECK(key_cache.sizes() == value_cache.sizes(), "K/V cache shape mismatch");
    TORCH_CHECK(
        query_tensor.size(0) <= key_cache.size(0),
        "query batch exceeds cache batch capacity"
    );
    TORCH_CHECK(
        query_tensor.size(2) > 0 && query_tensor.size(3) > 0,
        "num_heads and head_dim must be positive"
    );
    TORCH_CHECK(
        query_tensor.size(2) == key_cache.size(2),
        "Day 16 requires equal query and KV head counts"
    );
    TORCH_CHECK(
        query_tensor.size(3) == key_cache.size(3),
        "query and cache head_dim must match"
    );
    TORCH_CHECK(
        valid_length >= 1 && valid_length <= key_cache.size(1),
        "valid_length must be in [1, cache capacity]"
    );

    return decode_attention_baseline_cuda(
        query_tensor, key_cache, value_cache, valid_length
    );
}