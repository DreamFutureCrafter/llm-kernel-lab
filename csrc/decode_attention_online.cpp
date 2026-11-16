#include <torch/extension.h>

#include <cstdint>

#include "ops.h"


at::Tensor decode_attention_online_cuda(
    const at::Tensor& query_tensor,
    const at::Tensor& key_cache,
    const at::Tensor& value_cache,
    int64_t valid_length,
    int64_t num_splits
);

at::Tensor decode_attention_gqa_cuda(
    const at::Tensor& query_tensor,
    const at::Tensor& key_cache,
    const at::Tensor& value_cache,
    const at::Tensor& valid_lengths,
    int64_t num_splits
);


namespace {

void check_decode_tensors(
    const at::Tensor& query_tensor,
    const at::Tensor& key_cache,
    const at::Tensor& value_cache
) {
    const auto dtype = query_tensor.scalar_type();

    TORCH_CHECK(
        dtype == at::kFloat ||
        dtype == at::kHalf ||
        dtype == at::kBFloat16,
        "query_tensor must use float32, float16 or bfloat16"
    );

    for (const auto& tensor : {query_tensor, key_cache, value_cache}) {
        TORCH_CHECK(tensor.is_cuda(), "all tensors must be CUDA tensors");
        TORCH_CHECK(tensor.device() == query_tensor.device(), "device mismatch");
        TORCH_CHECK(tensor.scalar_type() == dtype, "dtype mismatch");
        TORCH_CHECK(tensor.dim() == 4, "all tensors must be four-dimensional");

        TORCH_CHECK(
            tensor.layout() == at::kStrided &&
            tensor.is_contiguous() &&
            !tensor.is_neg(),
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

    TORCH_CHECK(query_tensor.size(2) > 0, "num_heads must be positive");

    TORCH_CHECK(
        query_tensor.size(3) == key_cache.size(3),
        "query and cache head_dim must match"
    );

    TORCH_CHECK(
        query_tensor.size(3) >= 1 && query_tensor.size(3) <= 256,
        "online attention requires head_dim in [1, 256]"
    );
}

}  // namespace


at::Tensor decode_attention_online(
    const at::Tensor& query_tensor,
    const at::Tensor& key_cache,
    const at::Tensor& value_cache,
    int64_t valid_length,
    int64_t num_splits
) {
    check_decode_tensors(query_tensor, key_cache, value_cache);

    TORCH_CHECK(
        query_tensor.size(2) == key_cache.size(2),
        "query and KV head counts must match"
    );

    TORCH_CHECK(
        valid_length >= 1 && valid_length <= key_cache.size(1),
        "valid_length must be in [1, cache capacity]"
    );

    TORCH_CHECK(
        num_splits >= 1 && num_splits <= 32 && num_splits <= valid_length,
        "num_splits must be in [1, min(valid_length, 32)]"
    );

    return decode_attention_online_cuda(
        query_tensor, key_cache, value_cache, valid_length, num_splits
    );
}


at::Tensor decode_attention_gqa(
    const at::Tensor& query_tensor,
    const at::Tensor& key_cache,
    const at::Tensor& value_cache,
    const at::Tensor& valid_lengths,
    int64_t num_splits
) {
    check_decode_tensors(query_tensor, key_cache, value_cache);

    const int64_t batch_size = query_tensor.size(0);
    const int64_t num_query_heads = query_tensor.size(2);
    const int64_t num_kv_heads = key_cache.size(2);
    const int64_t capacity = key_cache.size(1);

    TORCH_CHECK(
        num_kv_heads > 0 && num_query_heads % num_kv_heads == 0,
        "Hq must be a positive multiple of Hkv"
    );

    TORCH_CHECK(
        num_splits >= 1 && num_splits <= 32,
        "num_splits must be in [1, 32]"
    );

    TORCH_CHECK(
        valid_lengths.device().is_cpu() &&
        valid_lengths.scalar_type() == at::kLong &&
        valid_lengths.layout() == at::kStrided &&
        valid_lengths.is_contiguous() &&
        !valid_lengths.is_neg(),
        "valid_lengths must be a contiguous CPU int64 tensor"
    );

    TORCH_CHECK(
        valid_lengths.dim() == 1 && valid_lengths.numel() == batch_size,
        "valid_lengths must have shape [B]"
    );

    if (batch_size > 0) {
        const auto* lengths = valid_lengths.data_ptr<int64_t>();

        for (int64_t batch_index = 0; batch_index < batch_size; ++batch_index) {
            TORCH_CHECK(
                lengths[batch_index] >= 1 && lengths[batch_index] <= capacity,
                "valid_lengths[", batch_index, "] must be in [1, cache capacity]"
            );
        }
    }

    return decode_attention_gqa_cuda(
        query_tensor, key_cache, value_cache, valid_lengths, num_splits
    );
}