#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <cuda_runtime.h>

#include <cstdint>
#include <limits>

namespace{
    __global__ void rope_fp32_kernel(
        const float* input_pointer, //输入张量[B,S,H,D]展平后的一维指针
        const float* cos_pointer,   //预先计算好的cos表指针[max_positions,D/2]
        const float* sin_pointer,   //sin表指针[max_positions,D/2]
        float* output_pointer,  
        int64_t num_pairs,          //总共多少对元素
        int64_t sequence_length,    //序列长度
        int64_t num_heads,          //注意力头数
        int64_t pairs_per_head,     //每个head内有多少对元素
        int64_t start_pos           //当前序列在整个上下文的起始位置
    ){
        const int64_t pair_index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;//全局索引
        if (pair_index >= num_pairs) return;
        const int64_t pair_in_head = pair_index % pairs_per_head;   //计算当前线程处理的是哪个head内的第几对
        const int64_t token_index = pair_index / (num_heads * pairs_per_head); //计算当前线程处理的是“全局展开后的第几个token”
        const int64_t sequence_index = token_index % sequence_length;       //
        const int64_t position = start_pos + sequence_index;
        const int64_t cache_offset = position * pairs_per_head + pair_in_head;
        const int64_t input_offset = pair_index * 2;
        const float even_value = input_pointer[input_offset];
        const float odd_value = input_pointer[input_offset + 1];
        const float cos_value = cos_pointer[cache_offset];
        const float sin_value = sin_pointer[cache_offset];

        output_pointer[input_offset] = even_value * cos_value - odd_value * sin_value;
        output_pointer[input_offset + 1] = even_value * sin_value + odd_value * cos_value;
    }

}//namespace

at::Tensor rope_cuda(
    const at::Tensor& input_tensor,
    const at::Tensor& cos_cache,
    const at::Tensor& sin_cache,
    int64_t start_pos
) {
    c10::cuda::CUDAGuard device_guard(input_tensor.device());
    at::Tensor output_tensor = at::empty_like(input_tensor);

    const int64_t num_pairs = input_tensor.numel() / 2;

    if (num_pairs == 0) return output_tensor;

    const int64_t sequence_length = input_tensor.size(1);
    const int64_t num_heads = input_tensor.size(2);
    const int64_t pairs_per_head = input_tensor.size(3) / 2;

    constexpr int threads_per_block = 256;

    const int64_t num_blocks = (num_pairs + threads_per_block - 1) / threads_per_block;

    TORCH_CHECK(
        num_blocks <= std::numeric_limits<int>::max(),
        "RoPE launch grid is too large"
    );

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    rope_fp32_kernel<<<
        static_cast<int>(num_blocks),
        threads_per_block,
        0,
        stream
    >>>(
        input_tensor.data_ptr<float>(),
        cos_cache.data_ptr<float>(),
        sin_cache.data_ptr<float>(),
        output_tensor.data_ptr<float>(),
        num_pairs,
        sequence_length,
        num_heads,
        pairs_per_head,
        start_pos
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return output_tensor;
}