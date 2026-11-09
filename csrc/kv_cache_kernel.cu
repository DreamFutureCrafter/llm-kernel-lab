#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <limits>


namespace {

constexpr int kThreadsPerBlock = 256;


template <typename scalar_t>
__global__ void kv_cache_append_kernel(
    const scalar_t* key_pointer,
    const scalar_t* value_pointer,
    scalar_t* key_cache_pointer,
    scalar_t* value_cache_pointer,
    int64_t num_elements,
    int64_t sequence_length,
    int64_t max_sequence_length,     //kv cache 预分配的最大token容量
    int64_t features_per_token,     //每个token含多少元素num_heads * nums_per_head
    int64_t start_pos
) {
    const int64_t input_index =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    if (input_index >= num_elements) return;
    

    const int64_t token_index = input_index / features_per_token;
    const int64_t feature_index = input_index % features_per_token;
    const int64_t batch_index = token_index / sequence_length;
    const int64_t sequence_index = token_index % sequence_length;

    const int64_t cache_index =
        (batch_index * max_sequence_length + start_pos + sequence_index)
        * features_per_token + feature_index;
 
    key_cache_pointer[cache_index] = key_pointer[input_index];
    value_cache_pointer[cache_index] = value_pointer[input_index];
}


template <typename scalar_t>
void launch_kv_cache_append(
    const at::Tensor& key_tensor,
    const at::Tensor& value_tensor,
    const at::Tensor& key_cache,
    const at::Tensor& value_cache,
    int64_t start_pos,
    int num_blocks,
    cudaStream_t stream
) {
    kv_cache_append_kernel<scalar_t>
        <<<num_blocks, kThreadsPerBlock, 0, stream>>>(
            key_tensor.data_ptr<scalar_t>(),
            value_tensor.data_ptr<scalar_t>(),
            key_cache.data_ptr<scalar_t>(),
            value_cache.data_ptr<scalar_t>(),
            key_tensor.numel(),
            key_tensor.size(1),
            key_cache.size(1),
            key_tensor.size(2) * key_tensor.size(3),
            start_pos
        );
}

}  // namespace


void kv_cache_append_cuda(
    const at::Tensor& key_tensor,
    const at::Tensor& value_tensor,
    const at::Tensor& key_cache,
    const at::Tensor& value_cache,
    int64_t start_pos
) {
    c10::cuda::CUDAGuard device_guard(key_tensor.device());

    const int64_t num_elements = key_tensor.numel();
    if (num_elements == 0) {
        return;
    }

    const int64_t num_blocks = 1 + (num_elements - 1) / kThreadsPerBlock;
    TORCH_CHECK(
        num_blocks <= std::numeric_limits<int>::max(),
        "KV cache append grid is too large"
    );

    const int blocks = static_cast<int>(num_blocks);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    switch (key_tensor.scalar_type()) {
        case at::kFloat:
            launch_kv_cache_append<float>(
                key_tensor, value_tensor, key_cache, value_cache,
                start_pos, blocks, stream
            );
            break;
        case at::kHalf:
            launch_kv_cache_append<at::Half>(
                key_tensor, value_tensor, key_cache, value_cache,
                start_pos, blocks, stream
            );
            break;
        case at::kBFloat16:
            launch_kv_cache_append<at::BFloat16>(
                key_tensor, value_tensor, key_cache, value_cache,
                start_pos, blocks, stream
            );
            break;
        default:
            TORCH_CHECK(false, "unsupported KV cache dtype");
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();
}