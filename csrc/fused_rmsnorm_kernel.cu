#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <limits>
#include <tuple>

namespace{
    constexpr int kWarpSize =  32;
    constexpr int kThreadsPerBlock = 256;
    constexpr int kMaxWarpsPerBlock = kThreadsPerBlock / kWarpSize;

    constexpr int kMaxCachedHiddenSize = 1024;
    constexpr int kValuesPerThread = kMaxCachedHiddenSize / kWarpSize;

    constexpr unsigned int kFullWarpMask = 0xffffffffu;
    
    //warp内部归约
    __device__ __forceinline__ float warp_sum(float value){
        for (int offset = kWarpSize / 2; offset > 0; offset /=2){
            value += __shfl_down_sync(kFullWarpMask, value, offset);
        }
        return __shfl_sync(kFullWarpMask, value, 0);
    }
    
    //fp32计算残差和，输入输出根据情况转换精度
    template <typename scalar_t>
    __device__ __forceinline__ float rounded_residual_sum(scalar_t input_value, scalar_t residual_value){
        const float sum_float =static_cast<float>(input_value) + static_cast<float>(residual_value);
        const scalar_t sum_stored =static_cast<scalar_t>(sum_float);    //转换精度
        return static_cast<float>(sum_stored);
    }

    template <typename scalar_t, bool CacheValues>
    __global__ void fused_add_rms_norm_kernel(
        const scalar_t* input,
        const scalar_t* residual,
        const scalar_t* weight,
        scalar_t* output,
        scalar_t* residual_output,
        int64_t num_rows,
        int64_t hidden_size,
        float epsilon
    ){
        const int lane_id =threadIdx.x % kWarpSize;
        const int warp_in_block = threadIdx.x / kWarpSize;
        const int64_t row = static_cast<int64_t>(blockIdx.x) * (blockDim.x / kWarpSize) + warp_in_block;
        
        if (row >= num_rows) return;

        const scalar_t* row_input = input + row * hidden_size;
        const scalar_t* row_residual = residual + row * hidden_size;
        scalar_t* row_output = output + row * hidden_size;
        scalar_t* row_residual_output = residual_output + row * hidden_size;

        //True时采用32线程，false时只有一个元素且不会被使用
        float cached_value[CacheValues ? kValuesPerThread : 1];
        float local_square_sum = 0.0f;

        if constexpr (CacheValues){ //在编译时判断条件，并丢弃不需要的分支
            #pragma unroll
            for (int value_index = 0; value_index < kValuesPerThread; value_index++){
                const int64_t column = lane_id + value_index * kWarpSize;
                float residual_value= 0.0f;
                if (column < hidden_size){
                    residual_value = rounded_residual_sum(row_input[column], row_residual[column]);
                }
                cached_value[value_index] = residual_value;
                local_square_sum += residual_value * residual_value;
            }
        }else{
            for (int64_t column = lane_id;column < hidden_size;column += kWarpSize) {
                const float residual_value =rounded_residual_sum(row_input[column],row_residual[column]);
                local_square_sum += residual_value * residual_value;
            }
        }
        const float row_square_sum = warp_sum(local_square_sum);
        const float mean_square = row_square_sum / static_cast<float>(hidden_size);
        const float inverse_rms = rsqrtf(mean_square + epsilon);

        if constexpr (CacheValues){
            #pragma unroll 
            for (int value_index = 0; value_index < kValuesPerThread; ++value_index){
                const int64_t column = lane_id + value_index * kWarpSize;
                if (column < hidden_size) {
                    const float residual_value = cached_value[value_index];
                    const float weight_value = static_cast<float>(weight[column]);
                    row_residual_output[column] = static_cast<scalar_t>(residual_value);
                    row_output[column] =static_cast<scalar_t>(residual_value * inverse_rms * weight_value);
                }
            }
        }else{
            for (int64_t column = lane_id;column < hidden_size;column += kWarpSize) {
                const float residual_value = rounded_residual_sum(row_input[column],row_residual[column]);
                const float weight_value = static_cast<float>(weight[column]);
                row_residual_output[column] = static_cast<scalar_t>(residual_value);
                row_output[column] = static_cast<scalar_t>(residual_value * inverse_rms * weight_value);
            }
        }
    }
};  //namespace

std::tuple<at::Tensor, at::Tensor> fused_add_rms_norm_cuda(
    const at::Tensor& input_tensor,
    const at::Tensor& residual,
    const at::Tensor& weight,
    double epsilon,
    bool cache_values
){
    const c10::cuda::CUDAGuard device_guard(input_tensor.device());
    at::Tensor output_tensor = at::empty_like(input_tensor);
    at::Tensor residual_output = at::empty_like(input_tensor);
    if (input_tensor.numel() == 0) {
        return std::make_tuple(output_tensor,residual_output);
    }
    const int64_t hidden_size = input_tensor.size(-1);
    const int64_t num_rows = input_tensor.numel() / hidden_size;
    const int warps_per_block =
        num_rows < kMaxWarpsPerBlock
            ? static_cast<int>(num_rows)
            : kMaxWarpsPerBlock;

    const int64_t blocks_needed =(num_rows + warps_per_block - 1) / warps_per_block;
    TORCH_CHECK(
        blocks_needed <= std::numeric_limits<int>::max(),
        "too many rows for one-dimensional grid"
    );

    const bool use_cached_kernel =cache_values && hidden_size <= kMaxCachedHiddenSize;
    const auto stream = at::cuda::getCurrentCUDAStream();
    //AT_DISPATCH_FLOATING_TYPES_AND2: 默认支持 FP32 和 FP64, 根据输入 Tensor 的数据类型，选择对应的 C++ 类型，并定义 scalar_t
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, input_tensor.scalar_type(), "fused_add_rms_norm",
        [&] {
            if (use_cached_kernel) {
                fused_add_rms_norm_kernel<scalar_t,true>
                <<<
                    static_cast<int>(blocks_needed),
                    warps_per_block * kWarpSize,
                    0,
                    stream
                >>>(
                    input_tensor.data_ptr<scalar_t>(),
                    residual.data_ptr<scalar_t>(),
                    weight.data_ptr<scalar_t>(),
                    output_tensor.data_ptr<scalar_t>(),
                    residual_output.data_ptr<scalar_t>(),
                    num_rows,
                    hidden_size,
                    static_cast<float>(epsilon)
                );
            } else {
                fused_add_rms_norm_kernel<
                    scalar_t,
                    false
                ><<<
                    static_cast<int>(blocks_needed),
                    warps_per_block * kWarpSize,
                    0,
                    stream
                >>>(
                    input_tensor.data_ptr<scalar_t>(),
                    residual.data_ptr<scalar_t>(),
                    weight.data_ptr<scalar_t>(),
                    output_tensor.data_ptr<scalar_t>(),
                    residual_output.data_ptr<scalar_t>(),
                    num_rows,
                    hidden_size,
                    static_cast<float>(epsilon)
                );
            }
        }
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return std::make_tuple(output_tensor,residual_output);
}
