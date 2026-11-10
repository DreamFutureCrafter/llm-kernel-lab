#include <torch/extension.h>
#include <torch/csrc/autograd/VariableTypeUtils.h>
#include <c10/core/InferenceMode.h>

#include <cstdint>

#include "ops.h"

/*
检查输入、调用kernel
*/
void kv_cache_append_cuda(
    const at::Tensor& key_tensor,
    const at::Tensor& value_tensor,
    const at::Tensor& key_cache,
    const at::Tensor& value_cache,
    int64_t start_pos
);

void fused_rope_kv_cache_append_cuda(
    const at::Tensor& key_tensor, const at::Tensor& value_tensor,
    const at::Tensor& key_cache, const at::Tensor& value_cache,
    const at::Tensor& cos_cache, const at::Tensor& sin_cache,
    int64_t start_pos
);

namespace {

// 仅在确认同设备且连续后调用。比较整个张量所占的字节区间。
bool overlaps(const at::Tensor& first, const at::Tensor& second) {
    if (first.numel() == 0 || second.numel() == 0) {
        return false;
    }

    const auto first_address =
        reinterpret_cast<std::uintptr_t>(first.data_ptr());
    const auto second_address =
        reinterpret_cast<std::uintptr_t>(second.data_ptr());

    if (first_address <= second_address) {
        return second_address - first_address < first.nbytes();
    }
    return first_address - second_address < second.nbytes();
}

void check_kv_inputs(
    const at::Tensor& key_tensor, const at::Tensor& value_tensor,
    const at::Tensor& key_cache, const at::Tensor& value_cache,
    int64_t start_pos
) {
    const auto dtype = key_tensor.scalar_type();
    TORCH_CHECK(
        dtype == at::kFloat || dtype == at::kHalf || dtype == at::kBFloat16,
        "K/V must use float32, float16 or bfloat16"
    );

    for (const auto& tensor : {key_tensor, value_tensor, key_cache, value_cache}) {
        TORCH_CHECK(tensor.is_cuda(), "all tensors must be CUDA tensors");
        TORCH_CHECK(tensor.device() == key_tensor.device(), "device mismatch");
        TORCH_CHECK(tensor.scalar_type() == dtype, "dtype mismatch");
        TORCH_CHECK(tensor.dim() == 4, "all tensors must be four-dimensional");
        TORCH_CHECK(
            tensor.layout() == at::kStrided && tensor.is_contiguous(),
            "all tensors must use contiguous strided layout"
        );
        TORCH_CHECK(!tensor.is_neg(), "negative views are unsupported");
        TORCH_CHECK(!tensor.requires_grad(), "KV cache writes are forward-only");
    }

    TORCH_CHECK(key_tensor.sizes() == value_tensor.sizes(), "K/V shape mismatch");
    TORCH_CHECK(key_cache.sizes() == value_cache.sizes(), "cache shape mismatch");
    TORCH_CHECK(
        key_tensor.size(2) > 0 && key_tensor.size(3) > 0,
        "H and D must be positive"
    );
    TORCH_CHECK(key_tensor.size(0) <= key_cache.size(0), "batch exceeds cache capacity");
    TORCH_CHECK(
        key_cache.size(2) == key_tensor.size(2) &&
        key_cache.size(3) == key_tensor.size(3),
        "cache H/D must match input H/D"
    );

    const int64_t capacity = key_cache.size(1);
    TORCH_CHECK(start_pos >= 0 && start_pos <= capacity, "start_pos outside cache");
    TORCH_CHECK(
        key_tensor.size(1) <= capacity - start_pos,
        "append exceeds cache capacity"
    );

    if (key_tensor.numel() == 0) {
        return;
    }

    TORCH_CHECK(
        c10::InferenceMode::is_enabled() ||
        (!key_cache.is_inference() && !value_cache.is_inference()),
        "update inference caches inside torch.inference_mode()"
    );
    TORCH_CHECK(!overlaps(key_cache, value_cache), "K/V caches overlap");

    for (const auto& source : {key_tensor, value_tensor}) {
        TORCH_CHECK(
            !overlaps(source, key_cache) && !overlaps(source, value_cache),
            "input and cache memory overlap"
        );
    }
}

void mark_caches_updated(
    const at::Tensor& key_cache, const at::Tensor& value_cache
) {
    if (!key_cache.is_inference()) {
        torch::autograd::increment_version(key_cache);
    }
    if (!value_cache.is_inference()) {
        torch::autograd::increment_version(value_cache);
    }
}

}  // namespace

void kv_cache_append_(
    const at::Tensor& key_tensor,
    const at::Tensor& value_tensor,
    const at::Tensor& key_cache,
    const at::Tensor& value_cache,
    int64_t start_pos
) {
    check_kv_inputs(key_tensor, value_tensor, key_cache, value_cache, start_pos);
    if (key_tensor.numel() == 0) {
        return;
    }
    kv_cache_append_cuda(key_tensor, value_tensor, key_cache, value_cache, start_pos);
    mark_caches_updated(key_cache, value_cache);
}

void fused_rope_kv_cache_append_(
    const at::Tensor& key_tensor, const at::Tensor& value_tensor,
    const at::Tensor& key_cache, const at::Tensor& value_cache,
    const at::Tensor& cos_cache, const at::Tensor& sin_cache,
    int64_t start_pos
) {
    check_kv_inputs(key_tensor, value_tensor, key_cache, value_cache, start_pos);

    const int64_t head_dim = key_tensor.size(3);
    TORCH_CHECK(head_dim % 2 == 0, "RoPE requires an even head_dim");

    for (const auto& table : {cos_cache, sin_cache}) {
        TORCH_CHECK(table.device() == key_tensor.device(), "RoPE table device mismatch");
        TORCH_CHECK(table.scalar_type() == at::kFloat, "RoPE tables must use float32");
        TORCH_CHECK(table.dim() == 2, "RoPE tables must be two-dimensional");
        TORCH_CHECK(
            table.layout() == at::kStrided && table.is_contiguous() && !table.is_neg(),
            "RoPE tables must use ordinary contiguous storage"
        );
        TORCH_CHECK(!table.requires_grad(), "RoPE tables must not require grad");
    }

    TORCH_CHECK(cos_cache.sizes() == sin_cache.sizes(), "RoPE table shape mismatch");
    TORCH_CHECK(cos_cache.size(1) == head_dim / 2, "wrong RoPE table width");

    const int64_t max_positions = cos_cache.size(0);
    TORCH_CHECK(
        start_pos <= max_positions &&
        key_tensor.size(1) <= max_positions - start_pos,
        "requested positions exceed RoPE table capacity"
    );

    if (key_tensor.numel() == 0) {
        return;
    }

    for (const auto& table : {cos_cache, sin_cache}) {
        TORCH_CHECK(
            !overlaps(table, key_cache) && !overlaps(table, value_cache),
            "RoPE table and output cache overlap"
        );
    }

    fused_rope_kv_cache_append_cuda(
        key_tensor, value_tensor, key_cache, value_cache,
        cos_cache, sin_cache, start_pos
    );
    mark_caches_updated(key_cache, value_cache);
}