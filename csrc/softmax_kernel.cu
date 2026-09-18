#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <cuda_runtime.h>

#include <math_constants.h>
#include <cstdint>

namespace {
    __global__ void rowwise_softmax_naive_kernel(const float* input, float* output, int64_t num_rows, int64_t num_columns){
        const int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        // 当前映射：一行对应一个线程
        // 注意：当行数较少时，大量线程会闲置
        if(row >= num_rows){  
            return;      
        }
        const float* row_input = input + row * num_columns;
        float* row_output = output + row * num_columns;
        float max_value = -CUDART_INF_F;
        for (int64_t column = 0; column < num_columns; ++column){
            max_value = fmaxf(max_value, row_input[column]);
        }

        float exponential_sum = 0.0f;
        for (int64_t column = 0; column < num_columns; ++column){
            exponential_sum += expf(row_input[column] - max_value);
        }

        const float inverse_sum = 1.0f / exponential_sum;

        for (int64_t column = 0; column < num_columns; ++column){
            row_output[column] = expf(row_input[column] - max_value) * inverse_sum;
        }

    }
}

at::Tensor rowwise_softmax_cuda(const at::Tensor& input_tensor){
    const c10::cuda::CUDAGuard device_guard(input_tensor.device());
    at::Tensor output_tensor = at::empty_like(input_tensor);

    if(input_tensor.numel() == 0) return output_tensor;

    const int64_t num_columns = input_tensor.size(-1);//获取列数
    const int64_t num_rows = input_tensor.numel() / num_columns;
    constexpr int threads_per_block = 256;
    const int blocks_per_grid = static_cast<int>((num_rows + threads_per_block -1)/threads_per_block);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    rowwise_softmax_naive_kernel<<<
        blocks_per_grid, threads_per_block, 0, stream
        >>>(
            input_tensor.data_ptr<float>(), 
            output_tensor.data_ptr<float>(),
            num_rows,
            num_columns
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output_tensor;
}