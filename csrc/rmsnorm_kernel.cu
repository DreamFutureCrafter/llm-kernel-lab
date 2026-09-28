 #include <ATen/ATen.h>
 #include <ATen/cuda/CUDAContext.h>
 #include <c10/cuda/CUDAGuard.h>
 #include <c10/cuda/CUDAException.h>
 #include <cuda_runtime.h>
 #include <cstdint>
 #include <limits>

 namespace{
    constexpr int kWarpSize = 32;
    constexpr int kThreadsPerBlock = 256;
    constexpr int kMaxWarpsPerBlock = kThreadsPerBlock / kWarpSize;
    constexpr unsigned int kFullWarpMask = 0xffffffffu;

    /*block version*/

    __global__ void rms_norm_block_kernel(const float* input, const float* weight, float* output, int64_t hidden_size, float epsilon){
        const int64_t row = static_cast<int64_t>(blockIdx.x);
        const int thread_id = threadIdx.x;  //每个线程对应每个列元素
        const float* row_input = input + row * hidden_size;
        float* row_output = output + row * hidden_size;

        float local_square_sum = 0.0f;
        for (int64_t column = thread_id; column < hidden_size; column += blockDim.x){
            const float value = row_input[column];
            local_square_sum += value*value;
        }
        __shared__ float shared_sums[kThreadsPerBlock];
        shared_sums[thread_id] = local_square_sum;
        __syncthreads();
        for (int stride = blockDim.x/2; stride > 0; stride >>= 1){
            if(thread_id < stride){
                shared_sums[thread_id] += shared_sums[thread_id + stride];
            }
            __syncthreads();
        }

        const float mean_square = shared_sums[0] / static_cast<float>(hidden_size);

        const float inverse_rms = rsqrtf(mean_square + epsilon);
        for (int64_t column = thread_id; column < hidden_size; column += blockDim.x){
            row_output[column] = row_input[column] * inverse_rms * weight[column];
        }
    }

    /*warp version*/
    __global__ void rms_norm_warp_kernel(const float* input, const float* weight, float* output, int64_t num_rows, int64_t hidden_size, float epsilon){
        const int lane_id = threadIdx.x % kWarpSize;
        const int warp_in_block = threadIdx.x / kWarpSize;
        const int warps_per_block = kThreadsPerBlock / kWarpSize;
        const int row = static_cast<int>(blockIdx.x) * warps_per_block + warp_in_block;     //计算第几个warp就是计算行号

        if(row >= num_rows) return;
        const float* row_input = input + row * hidden_size;
        float* row_output = output + row * hidden_size;

        float local_square_sum = 0.0f;

        for (int64_t column = lane_id; column < hidden_size; column += kWarpSize){
            const float value = row_input[column];
            local_square_sum += value * value;
        }

        for (int offset = kWarpSize / 2; offset > 0; offset >>= 1){
            local_square_sum += __shfl_down_sync(kFullWarpMask, local_square_sum, offset);
        }

        const float row_square_sum = __shfl_sync(kFullWarpMask, local_square_sum, 0);
        const float mean_square = row_square_sum / static_cast<float>(hidden_size);

        const float inverse_rms = rsqrtf(mean_square + epsilon);
        for (int64_t column = lane_id; column < hidden_size; column += kWarpSize){
            row_output[column] = row_input[column] * inverse_rms * weight[column];
        }
    }
 }

at::Tensor rms_norm_block_cuda(const at::Tensor& input_tensor,const at::Tensor& weight,double epsilon) {
    const c10::cuda::CUDAGuard device_guard(input_tensor.device());
    at::Tensor output_tensor =at::empty_like(input_tensor);

    if (input_tensor.numel() == 0) return output_tensor;

    const int64_t hidden_size = input_tensor.size(-1);
    const int64_t num_rows = input_tensor.numel() / hidden_size;

    TORCH_CHECK(num_rows<= std::numeric_limits<int>::max(),"too many rows for one-dimensional grid");
    
    const int blocks_per_grid =static_cast<int>(num_rows);
    cudaStream_t stream =at::cuda::getCurrentCUDAStream();

    rms_norm_block_kernel<<<blocks_per_grid, kThreadsPerBlock, 0, stream
                        >>>(
                            input_tensor.data_ptr<float>(),
                            weight.data_ptr<float>(),
                            output_tensor.data_ptr<float>(),
                            hidden_size,
                            static_cast<float>(epsilon)
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return output_tensor;
}

at::Tensor rms_norm_warp_cuda(const at::Tensor& input_tensor, const at::Tensor& weight, double epsilon) {
    const c10::cuda::CUDAGuard device_guard(input_tensor.device());

    at::Tensor output_tensor =at::empty_like(input_tensor);

    if (input_tensor.numel() == 0) return output_tensor;

    const int64_t hidden_size =input_tensor.size(-1);
    const int64_t num_rows =input_tensor.numel() / hidden_size;

    const int warps_per_block = num_rows < kMaxWarpsPerBlock ? static_cast<int>(num_rows) : kMaxWarpsPerBlock;
    const int threads_per_block =warps_per_block * kWarpSize;
    const int64_t blocks_needed =(num_rows + warps_per_block - 1) / warps_per_block;

    TORCH_CHECK(blocks_needed <= std::numeric_limits<int>::max(), "too many rows for one-dimensional grid");

    const int blocks_per_grid =static_cast<int>(blocks_needed);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    rms_norm_warp_kernel<<<
        blocks_per_grid,
        threads_per_block,
        0,
        stream
    >>>(
        input_tensor.data_ptr<float>(),
        weight.data_ptr<float>(),
        output_tensor.data_ptr<float>(),
        num_rows,
        hidden_size,
        static_cast<float>(epsilon)
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return output_tensor;
}