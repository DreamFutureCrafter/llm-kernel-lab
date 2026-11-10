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
struct FusedArguments {
    const scalar_t* key;
    const scalar_t* value;
    scalar_t* key_cache;
    scalar_t* value_cache;
    const float* cos_cache;
    const float* sin_cache;

    int64_t sequence_length;
    int64_t max_sequence_length;
    int64_t pairs_per_head;
    int64_t pairs_per_token;
    int64_t start_pos;
};

template <typename scalar_t, int kPairsPerThread>
__global__ void fused_rope_kv_cache_kernel(
    FusedArguments<scalar_t> args,
    int64_t num_groups
) {
    const int64_t group_index =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (group_index >= num_groups) {
        return;
    }

    const int64_t first_pair_index = group_index * kPairsPerThread;
    const int64_t token_index = first_pair_index / args.pairs_per_token;
    const int64_t first_pair_in_token = first_pair_index % args.pairs_per_token;
    const int64_t first_pair_in_head = first_pair_in_token % args.pairs_per_head;

    const int64_t batch_index = token_index / args.sequence_length;
    const int64_t sequence_index = token_index % args.sequence_length;
    const int64_t position = args.start_pos + sequence_index;

    const int64_t input_offset = 2 * first_pair_index;
    const int64_t table_offset = position * args.pairs_per_head + first_pair_in_head;
    const int64_t target_offset=2*((batch_index*args.max_sequence_length+position)*args.pairs_per_token + first_pair_in_token);

    #pragma unroll
    for (int pair_offset = 0; pair_offset < kPairsPerThread; ++pair_offset) {
        const int element_offset = 2 * pair_offset;
        const int64_t source = input_offset + element_offset;
        const int64_t target = target_offset + element_offset;

        const float even_value = static_cast<float>(args.key[source]);
        const float odd_value = static_cast<float>(args.key[source + 1]);
        const float cos_value = args.cos_cache[table_offset + pair_offset];
        const float sin_value = args.sin_cache[table_offset + pair_offset];

        const float rotated_even = even_value * cos_value - odd_value * sin_value;
        const float rotated_odd = even_value * sin_value + odd_value * cos_value;

        // 与分步路径相同的输出舍入，直接发生在最终 cache 写入处。
        args.key_cache[target] = static_cast<scalar_t>(rotated_even);
        args.key_cache[target + 1] = static_cast<scalar_t>(rotated_odd);

        args.value_cache[target] = args.value[source];
        args.value_cache[target + 1] = args.value[source + 1];
    }
}


template <typename scalar_t>
void launch_fused(
    const at::Tensor& key_tensor, const at::Tensor& value_tensor,
    const at::Tensor& key_cache, const at::Tensor& value_cache,
    const at::Tensor& cos_cache, const at::Tensor& sin_cache,
    int64_t start_pos, cudaStream_t stream
) {
    constexpr int kElementsPerGroup = 16 / sizeof(scalar_t);
    constexpr int kPairsPerGroup = kElementsPerGroup / 2;

    const int64_t head_dim = key_tensor.size(3);
    const int64_t pairs_per_head = head_dim / 2;
    const bool use_grouped = head_dim % kElementsPerGroup == 0;
    const int pairs_per_thread = use_grouped ? kPairsPerGroup : 1;

    const int64_t num_groups = (key_tensor.numel() / 2) / pairs_per_thread;
    const int64_t num_blocks = 1 + (num_groups - 1) / kThreadsPerBlock;
    TORCH_CHECK(num_blocks <= std::numeric_limits<int>::max(), "grid too large");

    FusedArguments<scalar_t> args{
        key_tensor.data_ptr<scalar_t>(), value_tensor.data_ptr<scalar_t>(),
        key_cache.data_ptr<scalar_t>(), value_cache.data_ptr<scalar_t>(),
        cos_cache.data_ptr<float>(), sin_cache.data_ptr<float>(),
        key_tensor.size(1), key_cache.size(1), pairs_per_head,
        key_tensor.size(2) * pairs_per_head, start_pos
    };

    const int blocks = static_cast<int>(num_blocks);
    if (use_grouped) {
        fused_rope_kv_cache_kernel<scalar_t, kPairsPerGroup>
            <<<blocks, kThreadsPerBlock, 0, stream>>>(args, num_groups);
    } else {
        fused_rope_kv_cache_kernel<scalar_t, 1>
            <<<blocks, kThreadsPerBlock, 0, stream>>>(args, num_groups);
    }
}

}  // namespace


void fused_rope_kv_cache_append_cuda(
    const at::Tensor& key_tensor, const at::Tensor& value_tensor,
    const at::Tensor& key_cache, const at::Tensor& value_cache,
    const at::Tensor& cos_cache, const at::Tensor& sin_cache,
    int64_t start_pos
) {
    if (key_tensor.numel() == 0) {
        return;
    }

    c10::cuda::CUDAGuard device_guard(key_tensor.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    switch (key_tensor.scalar_type()) {
        case at::kFloat:
            launch_fused<float>(
                key_tensor, value_tensor, key_cache, value_cache,
                cos_cache, sin_cache, start_pos, stream
            );
            break;
        case at::kHalf:
            launch_fused<at::Half>(
                key_tensor, value_tensor, key_cache, value_cache,
                cos_cache, sin_cache, start_pos, stream
            );
            break;
        case at::kBFloat16:
            launch_fused<at::BFloat16>(
                key_tensor, value_tensor, key_cache, value_cache,
                cos_cache, sin_cache, start_pos, stream
            );
            break;
        default:
            TORCH_CHECK(false, "unsupported fused RoPE dtype");
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();
}