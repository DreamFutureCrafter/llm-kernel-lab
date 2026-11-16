#pragma once

#include <ATen/ATen.h>

at::Tensor vector_add(const at::Tensor& input_a,const at::Tensor& input_b);
at::Tensor rowwise_softmax(const at::Tensor& input_tensor);
at::Tensor rowwise_softmax_block(const at::Tensor& input_tensor);
at::Tensor rowwise_softmax_warp(const at::Tensor& input_tensor);
at::Tensor rowwise_softmax_auto(const at::Tensor& input_tensor);

at::Tensor rms_norm_block(
    const at::Tensor& input_tensor,
    const at::Tensor& weight,
    double epsilon
);

at::Tensor rms_norm_warp(
    const at::Tensor& input_tensor,
    const at::Tensor& weight,
    double epsilon,
    bool vectorized
);

std::tuple<at::Tensor, at::Tensor> fused_add_rms_norm(
    const at::Tensor& input_tensor,
    const at::Tensor& weight,
    const at::Tensor& residual,
    double epsilon,
    bool cache_values
);

at::Tensor rope(
    const at::Tensor& input_tensor,
    const at::Tensor& cos_cache,
    const at::Tensor& sin_cache,
    int64_t start_pos
);

at::Tensor rope_optimized(
    const at::Tensor& input_tensor,
    const at::Tensor& cos_cache,
    const at::Tensor& sin_cache,
    int64_t start_pos,
    bool vectorized
);

void kv_cache_append_(
    const at::Tensor& key_tensor,
    const at::Tensor& value_tensor,
    const at::Tensor& key_cache,
    const at::Tensor& value_cache,
    int64_t start_pos
);

void fused_rope_kv_cache_append_(
    const at::Tensor& key_tensor, const at::Tensor& value_tensor,
    const at::Tensor& key_cache, const at::Tensor& value_cache,
    const at::Tensor& cos_cache, const at::Tensor& sin_cache,
    int64_t start_pos
);

at::Tensor decode_attention_baseline(
    const at::Tensor& query_tensor, const at::Tensor& key_cache,
    const at::Tensor& value_cache, int64_t valid_length
);

at::Tensor decode_attention_online(
    const at::Tensor& query_tensor,
    const at::Tensor& key_cache,
    const at::Tensor& value_cache,
    int64_t valid_length,
    int64_t num_splits
);

at::Tensor decode_attention_gqa(
    const at::Tensor& query_tensor,
    const at::Tensor& key_cache,
    const at::Tensor& value_cache,
    const at::Tensor& valid_lengths,
    int64_t num_splits
);