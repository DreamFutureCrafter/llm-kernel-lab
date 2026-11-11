#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <limits>

#include "ops.h"


namespace {

constexpr int kWarpSize = 32;
constexpr int kScoreThreads = 256;
constexpr int kWarpsPerBlock = kScoreThreads / kWarpSize;
constexpr int kValueThreads = 128;


template <typename scalar_t>        //算相似度分数，一个Warp算一个分数
__global__ void decode_score_kernel(
    const scalar_t* query_pointer,
    const scalar_t* key_pointer,
    float* score_pointer,
    int64_t num_scores,
    int64_t num_heads,
    int64_t head_dim,
    int64_t capacity,
    int64_t valid_length,
    float scale
) {
    const int lane = threadIdx.x % kWarpSize;
    const int warp_in_block = threadIdx.x / kWarpSize;
    const int64_t score_index =
        static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp_in_block;

    // 一个 warp 的所有 lane 都处理同一个 score，越界时整 warp 退出。
    if (score_index >= num_scores) {
        return;
    }

    const int64_t row_index = score_index / valid_length;
    const int64_t token_index = score_index % valid_length;
    const int64_t batch_index = row_index / num_heads;
    const int64_t head_index = row_index % num_heads;

    const int64_t query_offset = row_index * head_dim;
    const int64_t key_offset =
        ((batch_index * capacity + token_index) * num_heads + head_index)
        * head_dim;

    float local_sum = 0.0f;
    for (int64_t dimension = lane; dimension < head_dim; dimension += kWarpSize) {
        const float query_value =
            static_cast<float>(query_pointer[query_offset + dimension]);
        const float key_value =
            static_cast<float>(key_pointer[key_offset + dimension]);
        local_sum = fmaf(query_value, key_value, local_sum);    //融合相加，仅在最后结果发生一次舍入，local_sum=(query_value×key_value)+local_sum
    }

    for (int delta = kWarpSize / 2; delta > 0; delta >>= 1) {           //warp内部树形归约
        local_sum += __shfl_down_sync(0xffffffffu, local_sum, delta);
    }

    if (lane == 0) {
        score_pointer[score_index] = local_sum * scale;
    }
}


template <typename scalar_t>        //加权求和
__global__ void decode_value_kernel(
    const float* probability_pointer,
    const scalar_t* value_pointer,
    scalar_t* output_pointer,
    int64_t num_heads,
    int64_t head_dim,
    int64_t capacity,
    int64_t valid_length
) {
    const int64_t row_index = blockIdx.x;
    const int64_t batch_index = row_index / num_heads;
    const int64_t head_index = row_index % num_heads;

    const int64_t probability_offset = row_index * valid_length;
    const int64_t first_value_offset =
        (batch_index * capacity * num_heads + head_index) * head_dim;
    const int64_t token_stride = num_heads * head_dim;

    for (int64_t dimension = threadIdx.x;
         dimension < head_dim;
         dimension += blockDim.x) {
        float output_value = 0.0f;

        for (int64_t token_index = 0; token_index < valid_length; ++token_index) {
            const float probability =
                probability_pointer[probability_offset + token_index];
            const float value = static_cast<float>(
                value_pointer[first_value_offset + token_index * token_stride + dimension]
            );
            output_value = fmaf(probability, value, output_value);
        }

        output_pointer[row_index * head_dim + dimension] =
            static_cast<scalar_t>(output_value);
    }
}


template <typename scalar_t>
at::Tensor run_decode(
    const at::Tensor& query_tensor,
    const at::Tensor& key_cache,
    const at::Tensor& value_cache,
    int64_t valid_length,
    cudaStream_t stream
) {
    const int64_t batch_size = query_tensor.size(0);
    const int64_t num_heads = query_tensor.size(2);
    const int64_t head_dim = query_tensor.size(3);
    const int64_t capacity = key_cache.size(1);

    const int64_t num_rows = batch_size * num_heads;
    const int64_t num_scores = num_rows * valid_length;
    const int64_t score_blocks = 1 + (num_scores - 1) / kWarpsPerBlock;

    TORCH_CHECK(
        num_rows <= std::numeric_limits<int>::max() &&
        score_blocks <= std::numeric_limits<int>::max(),
        "decode attention grid is too large"
    );

    auto scores = at::empty(
        {num_rows, valid_length}, query_tensor.options().dtype(at::kFloat)
    );
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    decode_score_kernel<scalar_t>
        <<<static_cast<int>(score_blocks), kScoreThreads, 0, stream>>>(
            query_tensor.data_ptr<scalar_t>(),
            key_cache.data_ptr<scalar_t>(),
            scores.data_ptr<float>(),
            num_scores, num_heads, head_dim, capacity, valid_length, scale
        );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    // scores 连续、FP32、每行长度为 valid_length
    auto probabilities = rowwise_softmax_block(scores);
    auto output_tensor = at::empty_like(query_tensor);

    decode_value_kernel<scalar_t>
        <<<static_cast<int>(num_rows), kValueThreads, 0, stream>>>(
            probabilities.data_ptr<float>(),
            value_cache.data_ptr<scalar_t>(),
            output_tensor.data_ptr<scalar_t>(),
            num_heads, head_dim, capacity, valid_length
        );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return output_tensor;
}

}  // namespace


at::Tensor decode_attention_baseline_cuda(
    const at::Tensor& query_tensor,
    const at::Tensor& key_cache,
    const at::Tensor& value_cache,
    int64_t valid_length
) {
    c10::cuda::CUDAGuard device_guard(query_tensor.device());

    if (query_tensor.size(0) == 0) {
        return at::empty_like(query_tensor);
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    switch (query_tensor.scalar_type()) {
        case at::kFloat:
            return run_decode<float>(
                query_tensor, key_cache, value_cache, valid_length, stream
            );
        case at::kHalf:
            return run_decode<at::Half>(
                query_tensor, key_cache, value_cache, valid_length, stream
            );
        case at::kBFloat16:
            return run_decode<at::BFloat16>(
                query_tensor, key_cache, value_cache, valid_length, stream
            );
        default:
            TORCH_CHECK(false, "unsupported decode attention dtype");
    }
}