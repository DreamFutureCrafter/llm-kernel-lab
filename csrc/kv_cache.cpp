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

}  // namespace


void kv_cache_append_(
    const at::Tensor& key_tensor,
    const at::Tensor& value_tensor,
    const at::Tensor& key_cache,
    const at::Tensor& value_cache,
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
        TORCH_CHECK(!tensor.requires_grad(), "kv_cache_append_ is forward-only");
    }

    TORCH_CHECK(key_tensor.sizes() == value_tensor.sizes(), "K/V shape mismatch");
    TORCH_CHECK(key_cache.sizes() == value_cache.sizes(), "cache shape mismatch");

    const int64_t batch_size = key_tensor.size(0);
    const int64_t sequence_length = key_tensor.size(1);
    const int64_t num_kv_heads = key_tensor.size(2);
    const int64_t head_dim = key_tensor.size(3);
    const int64_t max_sequence_length = key_cache.size(1);

    TORCH_CHECK(num_kv_heads > 0 && head_dim > 0, "H and D must be positive");
    TORCH_CHECK(batch_size <= key_cache.size(0), "batch exceeds cache capacity");
    TORCH_CHECK(
        key_cache.size(2) == num_kv_heads && key_cache.size(3) == head_dim,
        "cache H/D must match input H/D"
    );
    TORCH_CHECK(
        start_pos >= 0 && start_pos <= max_sequence_length,
        "start_pos outside cache capacity"
    );
    TORCH_CHECK(
        sequence_length <= max_sequence_length - start_pos,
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

    kv_cache_append_cuda(key_tensor, value_tensor, key_cache, value_cache, start_pos);

    if (!key_cache.is_inference()) {    //告诉 PyTorch，key_cache 已经被原地修改了
        torch::autograd::increment_version(key_cache);//把key_cache版本号+1
    }
    if (!value_cache.is_inference()) {
        torch::autograd::increment_version(value_cache);
    }
}