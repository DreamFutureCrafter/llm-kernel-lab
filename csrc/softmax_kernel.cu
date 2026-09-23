#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <cuda_runtime.h>

#include <math_constants.h>
#include <cstdint>


namespace {
    constexpr int kThreadsPerBlock = 256; 
    constexpr int kWarpSize = 32;
    constexpr int kMaxWarpPerBlock = kThreadsPerBlock / kWarpSize;

    constexpr unsigned int kFullWarpMask = 0xffffffffu;

    /*warp max reduction(day6 warp shuffle)
    每个shuffle读取其它lane的寄存器，最后归约得到max，并保存在lane 0
    */
    __device__ __forceinline__ float warp_reduce_max(float value){
        for (int offset = kWarpSize / 2; offset > 0; offset >>= 1){
            const float other_value = __shfl_down_sync(kFullWarpMask, value, offset); //取lane_id+offset的值
            value = fmaxf(value, other_value);
        }
        return value;
    }

    /*warp sum reduction*/
    __device__ __forceinline__ float warp_reduce_sum(float value){
        for (int offset = kWarpSize / 2; offset > 0; offset >>= 1){
            value += __shfl_down_sync(kFullWarpMask, value, offset);
        }
        return value;
    }


    //baseline(day4),每行对应一个线程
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
    /*一个block内的所有线程处理一行数据*/
    __global__ void rowwise_softmax_block_kernel(const float* input, float* output, int64_t num_columns){
        const int64_t row = static_cast<int64_t>(blockIdx.x);
        const int64_t thread_id = static_cast<int64_t>(threadIdx.x);

        const float* row_input = input + row * num_columns;
        float* row_output = output + row * num_columns;

        __shared__ float shared_values[kThreadsPerBlock];
        /*每个线程计算自己负责元素的局部最大值
        当 num_columns 大于 blockDim.x 时，每个线程通过 column += blockDim.x 处理多个元素。
        */
        float local_max = -CUDART_INF_F;
        for (int64_t column = thread_id; column < num_columns; column+=blockDim.x){
            local_max = fmaxf(local_max, row_input[column]); 
        }
        shared_values[thread_id] = local_max;
        __syncthreads();    //保证所有线程都已经完成局部最值写入共享内存
        /*
        树形归约
        寻找block内部的最大值（这一行数据的最大值）
        */
        for (int stride = blockDim.x/2; stride > 0; stride >>=1){
            if (thread_id < stride){
                shared_values[thread_id] = fmaxf(shared_values[thread_id], shared_values[thread_id + stride]);
            }
            __syncthreads();    //保证本轮写入完成，才能进入下一轮
        }
    
        const float row_max = shared_values[0];
        __syncthreads();
        float local_sum = 0.0f;
        //计算局部行和，存放进共享内存
        for (int64_t column = thread_id; column < num_columns; column+=blockDim.x){
            local_sum += expf(row_input[column] - row_max);
        }

        shared_values[thread_id] = local_sum;

        __syncthreads();
        //累和局部行和
        for (int stride = blockDim.x/2; stride > 0; stride>>=1){
            if(thread_id < stride){
                shared_values[thread_id] += shared_values[thread_id + stride];
            }
            __syncthreads();
        }

        const float row_sum = shared_values[0];
        const float inverse_sum = 1.0f/row_sum;

        for (int64_t column = thread_id; column < num_columns; column+=blockDim.x){
            row_output[column] = expf(row_input[column] - row_max) * inverse_sum;
        }
    }

    /*day 6 warp softmax
    一个block含多个warp → 处理多行(一个warp处理一行)
    */
    __global__ void rowwise_softmax_warp_kernel(const float* input, float* output, int64_t num_rows, int64_t num_columns){

        const int warp_id_in_block = static_cast<int>(threadIdx.x) / kWarpSize; //向下取整
        const int lane_id = static_cast<int>(threadIdx.x) % kWarpSize;
        const int warps_per_block = static_cast<int>(blockDim.x) / kWarpSize;
        // 全局看行号，不是从block内部重新编号
        const int64_t row = static_cast<int64_t>(blockIdx.x) * warps_per_block + warp_id_in_block;
        
        /*row对整个warp都相同
        所以无效行会让warp一起退出，不会出现部分lane退出，部分执行full mask shuffle的问题
        */
        if (row >= num_rows) return;
        const float* row_input = input + row * num_columns;
        float* row_output = output + row * num_columns; 
        float local_max = - CUDART_INF_F;

        for (int64_t column = lane_id; column < num_columns; column += kWarpSize){
            local_max = fmaxf(local_max, row_input[column]);
        }
        local_max = warp_reduce_max(local_max);     //__shfl_down_sync 自带同步

        const float row_max = __shfl_sync(kFullWarpMask, local_max, 0); //把lane0的max广播给其它lane

        float local_sum = 0.0f;
        for (int64_t column = lane_id; column < num_columns; column+=kWarpSize){
            local_sum += expf(row_input[column] - row_max);
        }
        local_sum = warp_reduce_sum(local_sum);     //已经内部同步过

        const float row_sum = __shfl_sync(kFullWarpMask, local_sum, 0); //广播sum
        const float inverse_sum = 1.0f/row_sum;

        for (int64_t column = lane_id; column < num_columns; column+=kWarpSize){
            row_output[column] = expf(row_input[column] - row_max) * inverse_sum;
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

at::Tensor rowwise_softmax_block_cuda(const at::Tensor& input_tensor){
    const c10::cuda::CUDAGuard device_guard(input_tensor.device());
    at::Tensor output_tensor = at::empty_like(input_tensor);
    if(input_tensor.numel() == 0) return output_tensor;

    const int64_t num_columns = input_tensor.size(-1);
    const int64_t num_rows = input_tensor.numel() / num_columns;

    const int64_t blocks_per_grid = static_cast<int>(num_rows);//gridDim.x有硬上限，最大值是2^31-1，这样设定存在一定隐患？但是也要考虑显存容量是否会更早成为限制

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    rowwise_softmax_block_kernel<<<blocks_per_grid, kThreadsPerBlock, 0, stream
                            >>>(
                                input_tensor.data_ptr<float>(),
                                output_tensor.data_ptr<float>(),
                                num_columns);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return output_tensor;

}

at::Tensor rowwise_softmax_warp_cuda(const at::Tensor& input_tensor){
    const c10::cuda::CUDAGuard device_guard(input_tensor.device());
    at::Tensor output_tensor = at::empty_like(input_tensor);

    if (input_tensor.numel() == 0) return output_tensor;

    const int64_t num_columns =input_tensor.size(-1);
    const int64_t num_rows =input_tensor.numel() / num_columns;

    /*
    行数少于 8 时，只启动实际需要的 Warp。

    1 行 → 32 threads
    2 行 → 64 threads
    ...
    8 行及以上 → 256 threads
    */
    const int warps_per_block = num_rows < kMaxWarpPerBlock ? static_cast<int>(num_rows): kMaxWarpPerBlock;
    const int threads_per_block = warps_per_block * kWarpSize;
    const int blocks_per_grid =static_cast<int>((num_rows+ warps_per_block- 1) / warps_per_block);

    cudaStream_t stream =at::cuda::getCurrentCUDAStream();

    rowwise_softmax_warp_kernel<<<blocks_per_grid,threads_per_block,0,stream
                            >>>(
                                input_tensor.data_ptr<float>(),
                                output_tensor.data_ptr<float>(),
                                num_rows,
                                num_columns
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return output_tensor;

    }