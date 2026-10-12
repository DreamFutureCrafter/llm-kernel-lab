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

    //warp内部求和归约
    __device__ __forceinline__ float warp_sum(float value){
        for (int offset = kWarpSize / 2; offset > 0; offset >>= 1){
            value += __shfl_down_sync(kFullWarpMask, value, offset);
        }
        return __shfl_sync(kFullWarpMask, value, 0);    //把value广播到所有lane
    }

    // scalar_t 决定存储类型,
    template <typename scalar_t>
    __global__ void rms_norm_block_kernel(const scalar_t* input,const scalar_t* weight,scalar_t* output,int64_t hidden_size,float epsilon) {
        const int64_t row = static_cast<int64_t>(blockIdx.x);

        const int thread_id = threadIdx.x;
        const scalar_t* row_input = input + row * hidden_size;
        scalar_t* row_output = output + row * hidden_size;
        float local_square_sum = 0.0f;

        for (int64_t column = thread_id; column < hidden_size; column += blockDim.x) {
            const float value = static_cast<float>(row_input[column]);
            local_square_sum += value * value;
        }

        __shared__ float shared_sums[kThreadsPerBlock];
        shared_sums[thread_id] = local_square_sum;
        __syncthreads();

        for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
            if (thread_id < stride) {
                shared_sums[thread_id] += shared_sums[thread_id + stride];
            }
            __syncthreads();
        }

        const float mean_square = shared_sums[0] / static_cast<float>(hidden_size);
        const float inverse_rms = rsqrtf(mean_square + epsilon);

        for (int64_t column = thread_id; column < hidden_size; column += blockDim.x) {
            row_output[column] = static_cast<scalar_t>(static_cast<float>(row_input[column]) * inverse_rms * static_cast<float>(weight[column]));
        }
    }

    template <typename scalar_t>
    __global__ void rms_norm_warp_kernel(const scalar_t* input,const scalar_t* weight, scalar_t* output,int64_t num_rows,int64_t hidden_size,float epsilon) {
        const int lane_id = threadIdx.x % kWarpSize;
        const int warp_in_block = threadIdx.x / kWarpSize;
        const int64_t row = static_cast<int64_t>(blockIdx.x) * (blockDim.x / kWarpSize) + warp_in_block;

        // 同一个 Warp 的所有线程同时退出，剩余 Warp 的 full-mask Shuffle 仍然安全。
        if (row >= num_rows) return;

        const scalar_t* row_input = input + row * hidden_size;
        scalar_t* row_output = output + row * hidden_size;
        float local_square_sum = 0.0f;
        for (int64_t column = lane_id; column < hidden_size; column += kWarpSize) {
            const float value = static_cast<float>(row_input[column]);
            local_square_sum += value * value;
        }

        const float row_square_sum = warp_sum(local_square_sum);
        const float mean_square = row_square_sum / static_cast<float>(hidden_size);
        const float inverse_rms = rsqrtf(mean_square + epsilon);

        for (int64_t column = lane_id; column < hidden_size; column += kWarpSize) {
            row_output[column] = static_cast<scalar_t>(static_cast<float>(row_input[column]) * inverse_rms * static_cast<float>(weight[column]));
        }
    }

    // 一个 Pack 占 16 字节,4 个 FP32，或者 8 个 FP16/BF16
    template <typename scalar_t>
    struct  alignas(16) Pack16{
        scalar_t values[16 / sizeof(scalar_t)];
    };

    template <typename scalar_t>
    __global__ void rms_norm_warp_vector_kernel(
        const scalar_t* input, 
        const scalar_t* weight, 
        scalar_t* output, 
        int64_t num_rows,
        int64_t hidden_size,
        float epsilon
    ){
        constexpr int kElementsPerPack = 16 / sizeof(scalar_t);
        static_assert(sizeof(Pack16<scalar_t>) == 16, "Pack must contain exactly 16 bytes");
        const int lane_id = threadIdx.x % kWarpSize;
        const int warp_in_block = threadIdx.x / kWarpSize;
        const int64_t row = static_cast<int64_t>(blockIdx.x) * (blockDim.x / kWarpSize) + warp_in_block;

        if (row >= num_rows) return;

        //创建pack16类型的指针，指针指向这一行第一个16字节的pack
        const auto* row_input_packs = reinterpret_cast<const Pack16<scalar_t>*>(input + row * hidden_size);
        const auto* weight_packs = reinterpret_cast<const Pack16<scalar_t>*>(weight);
        auto* row_output_packs = reinterpret_cast<Pack16<scalar_t>*>(output + row * hidden_size);

        const int64_t num_packs = hidden_size / kElementsPerPack;   //计算该行有多少16字节的pack
        float local_square_sum = 0.0f;

        for (int64_t pack_index = lane_id; pack_index < num_packs; pack_index += kWarpSize){   //第一层循环取pack
            const Pack16<scalar_t> input_pack = row_input_packs[pack_index];    //读第pack_index个pack，存放到input_pack

            #pragma unroll      //循环展开，小循环（一版8次以内）减少循环控制开销，给指令优化创造条件；但是可能增加代码体积和寄存器压力
            for (int element_index = 0; element_index < kElementsPerPack; ++element_index){ //第二层循环取pack中的元素
                const float value = static_cast<float>(input_pack.values[element_index]);
                local_square_sum += value * value;
            }
        }

        const float row_square_sum = warp_sum(local_square_sum);        //warp内的32个lane归约得到最终值
        const float mean_square = row_square_sum / static_cast<float>(hidden_size);
        const float inverse_rms = rsqrtf(mean_square + epsilon);

        for (int64_t pack_index = lane_id; pack_index < num_packs; pack_index += kWarpSize){
            const Pack16<scalar_t> input_pack = row_input_packs[pack_index];
            const Pack16<scalar_t> weight_pack = weight_packs[pack_index];
            Pack16<scalar_t> output_pack;

            #pragma unroll
            for (int element_index = 0; element_index < kElementsPerPack; ++element_index){
                output_pack.values[element_index] = static_cast<scalar_t>(
                    static_cast<float>(
                        input_pack.values[element_index]) * 
                        inverse_rms * 
                        static_cast<float>(weight_pack.values[element_index]));
            }
            row_output_packs[pack_index] = output_pack;
        }
    }

    bool aligned16(const void* pointer) {           //检查指针16字节是否对齐
        return reinterpret_cast<std::uintptr_t>(pointer) % 16 == 0;
    }

//      /*block version*/
//     __global__ void rms_norm_block_kernel(const float* input, const float* weight, float* output, int64_t hidden_size, float epsilon){
//         const int64_t row = static_cast<int64_t>(blockIdx.x);
//         const int thread_id = threadIdx.x;  //每个线程对应每个列元素
//         const float* row_input = input + row * hidden_size;
//         float* row_output = output + row * hidden_size;

//         float local_square_sum = 0.0f;
//         for (int64_t column = thread_id; column < hidden_size; column += blockDim.x){
//             const float value = row_input[column];
//             local_square_sum += value*value;
//         }
//         __shared__ float shared_sums[kThreadsPerBlock];
//         shared_sums[thread_id] = local_square_sum;
//         __syncthreads();
//         for (int stride = blockDim.x/2; stride > 0; stride >>= 1){
//             if(thread_id < stride){
//                 shared_sums[thread_id] += shared_sums[thread_id + stride];
//             }
//             __syncthreads();
//         }

//         const float mean_square = shared_sums[0] / static_cast<float>(hidden_size);

//         const float inverse_rms = rsqrtf(mean_square + epsilon);
//         for (int64_t column = thread_id; column < hidden_size; column += blockDim.x){
//             row_output[column] = row_input[column] * inverse_rms * weight[column];
//         }
//     }

//     /*warp version*/
//     __global__ void rms_norm_warp_kernel(const float* input, const float* weight, float* output, int64_t num_rows, int64_t hidden_size, float epsilon){
//         const int lane_id = threadIdx.x % kWarpSize;
//         const int warp_in_block = threadIdx.x / kWarpSize;
//         const int warps_per_block = kThreadsPerBlock / kWarpSize;
//         const int row = static_cast<int>(blockIdx.x) * warps_per_block + warp_in_block;     //计算第几个warp就是计算行号

//         if(row >= num_rows) return;
//         const float* row_input = input + row * hidden_size;
//         float* row_output = output + row * hidden_size;

//         float local_square_sum = 0.0f;

//         for (int64_t column = lane_id; column < hidden_size; column += kWarpSize){
//             const float value = row_input[column];
//             local_square_sum += value * value;
//         }

//         for (int offset = kWarpSize / 2; offset > 0; offset >>= 1){
//             local_square_sum += __shfl_down_sync(kFullWarpMask, local_square_sum, offset);
//         }

//         const float row_square_sum = __shfl_sync(kFullWarpMask, local_square_sum, 0);
//         const float mean_square = row_square_sum / static_cast<float>(hidden_size);

//         const float inverse_rms = rsqrtf(mean_square + epsilon);
//         for (int64_t column = lane_id; column < hidden_size; column += kWarpSize){
//             row_output[column] = row_input[column] * inverse_rms * weight[column];
//         }
//     } 
 }

at::Tensor rms_norm_block_cuda(const at::Tensor& input_tensor,const at::Tensor& weight,double epsilon) {
    const c10::cuda::CUDAGuard device_guard(input_tensor.device());
    at::Tensor output_tensor =at::empty_like(input_tensor);

    if (input_tensor.numel() == 0) return output_tensor;

    const int64_t hidden_size = input_tensor.size(-1);
    const int64_t num_rows = input_tensor.numel() / hidden_size;

    TORCH_CHECK(num_rows<= std::numeric_limits<int>::max(),"too many rows for one-dimensional grid");
    
    const auto stream =at::cuda::getCurrentCUDAStream();

    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, input_tensor.scalar_type(), "rms_norm_block",
        [&] {
            rms_norm_block_kernel<scalar_t><<<
                static_cast<int>(num_rows),
                kThreadsPerBlock,
                0,
                stream
            >>>(
                input_tensor.data_ptr<scalar_t>(),
                weight.data_ptr<scalar_t>(),
                output_tensor.data_ptr<scalar_t>(),
                hidden_size,
                static_cast<float>(epsilon)
            );
        }
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return output_tensor;
}

at::Tensor rms_norm_warp_cuda(const at::Tensor& input_tensor, const at::Tensor& weight, double epsilon, bool vectorized) {
    const c10::cuda::CUDAGuard device_guard(input_tensor.device());
    at::Tensor output_tensor =at::empty_like(input_tensor);

    if (input_tensor.numel() == 0) return output_tensor;

    const int64_t hidden_size = input_tensor.size(-1);
    const int64_t num_rows = input_tensor.numel() / hidden_size;
    const int warps_per_block = num_rows < kMaxWarpsPerBlock ? static_cast<int>(num_rows) : kMaxWarpsPerBlock;

    const int64_t blocks_needed = (num_rows + warps_per_block - 1) / warps_per_block;

    TORCH_CHECK(blocks_needed <= std::numeric_limits<int>::max(), "too many rows for one-dimensional grid");
    const auto stream = at::cuda::getCurrentCUDAStream();

    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, input_tensor.scalar_type(), "rms_norm_warp",
        [&] {
            constexpr int kElementsPerPack = 16 / sizeof(scalar_t);
            const bool use_vectorized_kernel =      
                vectorized &&
                hidden_size % kElementsPerPack == 0 &&
                aligned16(input_tensor.data_ptr<scalar_t>()) &&
                aligned16(weight.data_ptr<scalar_t>()) &&
                aligned16(output_tensor.data_ptr<scalar_t>());  //满足向量化条件才启动，否则退回普通版本
            if (use_vectorized_kernel) {
                rms_norm_warp_vector_kernel<scalar_t><<<
                    static_cast<int>(blocks_needed),
                    warps_per_block * kWarpSize,
                    0,
                    stream
                >>>(
                    input_tensor.data_ptr<scalar_t>(),
                    weight.data_ptr<scalar_t>(),
                    output_tensor.data_ptr<scalar_t>(),
                    num_rows,
                    hidden_size,
                    static_cast<float>(epsilon)
                );
            } else {
                rms_norm_warp_kernel<scalar_t><<<
                    static_cast<int>(blocks_needed),
                    warps_per_block * kWarpSize,
                    0,
                    stream
                >>>(
                    input_tensor.data_ptr<scalar_t>(),
                    weight.data_ptr<scalar_t>(),
                    output_tensor.data_ptr<scalar_t>(),
                    num_rows,
                    hidden_size,
                    static_cast<float>(epsilon)
                );
            }
        }
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return output_tensor;
}