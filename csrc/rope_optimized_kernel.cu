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
    struct alignas(16) Pack16 {         //alignas(16)要求Pack16类型的对象起始地址按照16字节对齐 address mod 16 =0
        scalar_t values[16 / sizeof(scalar_t)];    //每个数组能放多少个元素
    };                                                                  

    template <typename scalar_t, int kPairsPerThread, bool kVectorized>   //kPairsPerThread一个线程处理多少对元素
    __global__ void rope_grouped_kernel(            //执行旋转
        const scalar_t* input_pointer,
        const float* cos_pointer,
        const float* sin_pointer,
        scalar_t* output_pointer,
        int64_t num_groups,         //整个张量要分多少组
        int64_t sequence_length,    //整条序列包含多少token，即S
        int64_t num_heads,
        int64_t pairs_per_head,
        int64_t start_pos
    ){
        static_assert(sizeof(Pack16<scalar_t>) == 16);
        if constexpr (kVectorized) static_assert(2 * kPairsPerThread * sizeof(scalar_t) == 16);
        
        const int64_t group_index =static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (group_index >= num_groups) return;
        
        const int64_t first_pair_index = group_index * kPairsPerThread;     //当前线程负责的第一对元素，在整个张量中的全局 Pair 编号
        const int64_t first_pair_in_head = first_pair_index % pairs_per_head;   // 当前线程负责的第一对元素，在所属 Head 内的局部 Pair 编号
        const int64_t token_index = first_pair_index / (num_heads * pairs_per_head);
        const int64_t sequence_index = token_index % sequence_length;       //当前线程处理的元素，属于一条序列中的第几个Token
        const int64_t position = start_pos + sequence_index;            //当前元素的绝对位置（对应行）
        const int64_t input_offset = first_pair_index * 2;  //当前对元素，在输入数组中的起始下标
        const int64_t cache_offset = position * pairs_per_head + first_pair_in_head; //cos/sin表二维索引

        Pack16<scalar_t> input_pack;
        Pack16<scalar_t> output_pack;

        if constexpr (kVectorized) {
            // 从当前 Group 的起始地址，按 Pack16 类型读取 16 字节数据
            // 该路径要求起始地址满足 16 字节对齐
            input_pack = *reinterpret_cast<const Pack16<scalar_t>*>(input_pointer + input_offset);//第一个*解引用，第二个*目的是重新定义数据指针的类型为Pack16<scalar_t>
        }    
            

        #pragma unroll
        for (int pair_offset = 0; pair_offset < kPairsPerThread; ++pair_offset){
            const int even_offset = 2 * pair_offset;    
            const int odd_offset = even_offset + 1;
            float even_value;
            float odd_value;

            if constexpr (kVectorized){
                even_value = static_cast<float>(input_pack.values[even_offset]);
                odd_value = static_cast<float>(input_pack.values[odd_offset]);
            }else{
                even_value = static_cast<float>(input_pointer[input_offset + even_offset]);
                odd_value = static_cast<float>(input_pointer[input_offset + odd_offset]);
            }

            const float cos_value = cos_pointer[cache_offset + pair_offset];
            const float sin_value = sin_pointer[cache_offset + pair_offset];

            // 旋转在 FP32 中完成，最终写回时再转换 dtype。
            const float output_even = even_value * cos_value - odd_value * sin_value;
            const float output_odd = even_value * sin_value + odd_value * cos_value;
            if constexpr (kVectorized) {
                output_pack.values[even_offset] = static_cast<scalar_t>(output_even);
                output_pack.values[odd_offset] = static_cast<scalar_t>(output_odd);
            } else {
                output_pointer[input_offset + even_offset] = static_cast<scalar_t>(output_even);
                output_pointer[input_offset + odd_offset] = static_cast<scalar_t>(output_odd);
            }
        }
        if constexpr (kVectorized) {
            *reinterpret_cast<Pack16<scalar_t>*>(output_pointer + input_offset) = output_pack;
        }
    }

    template <typename scalar_t, int kPairsPerThread, bool kVectorized>
    void launch_rope_grouped(       //计算线程和block，启动kernel
        const at::Tensor& input_tensor,
        const at::Tensor& cos_cache,
        const at::Tensor& sin_cache,
        at::Tensor& output_tensor,
        int64_t start_pos,
        cudaStream_t stream
    ) {
        const int64_t num_pairs = input_tensor.numel() / 2;
        const int64_t num_groups = num_pairs / kPairsPerThread;
        const int64_t num_blocks = 1 + (num_groups - 1) / kThreadsPerBlock;

        TORCH_CHECK(
            num_blocks <= std::numeric_limits<int>::max(),
            "RoPE launch grid is too large"
        );

        rope_grouped_kernel<scalar_t, kPairsPerThread, kVectorized>
            <<<static_cast<int>(num_blocks), kThreadsPerBlock, 0, stream>>>(
                input_tensor.data_ptr<scalar_t>(),
                cos_cache.data_ptr<float>(),
                sin_cache.data_ptr<float>(),
                output_tensor.data_ptr<scalar_t>(),
                num_groups,
                input_tensor.size(1),
                input_tensor.size(2),
                input_tensor.size(3) / 2,
                start_pos
            );
    }

    template <typename scalar_t>
    void select_rope_kernel(    //选择使用哪种kernel
        const at::Tensor& input_tensor,
        const at::Tensor& cos_cache,
        const at::Tensor& sin_cache,
        at::Tensor& output_tensor,
        int64_t start_pos,
        bool vectorized,
        cudaStream_t stream
    ) {
        constexpr int kElementsPerPack = 16 / sizeof(scalar_t); //16字节数据包能容纳的元素数量
        constexpr int kPairsPerPack = kElementsPerPack / 2;     //每个数据包有多少对元素

        const bool width_supports_pack = input_tensor.size(3) % kElementsPerPack == 0;  //判断一个head中的元素能不能整包划分
        //如果不能整包划分，那就不能采用向量化访存，
        //因为kernel中const int64_t cache_offset = position * pairs_per_head + first_pair_in_head;
        //cos_pointer[cache_offset + pair_offset]
        //这里是假设一个group中所有元素都属于同一个head，只计算一次 cache_offset，后面直接 + pair_offset 读取连续的 cos/sin
        const bool input_aligned = 
            reinterpret_cast<std::uintptr_t>(input_tensor.data_ptr<scalar_t>()) % 16 == 0;
        const bool output_aligned =
            reinterpret_cast<std::uintptr_t>(output_tensor.data_ptr<scalar_t>()) % 16 == 0;

        if (!width_supports_pack) {
            launch_rope_grouped<scalar_t, 1, false>(
                input_tensor, cos_cache, sin_cache, output_tensor, start_pos, stream
            );
        } else if (vectorized && input_aligned && output_aligned) {
            launch_rope_grouped<scalar_t, kPairsPerPack, true>(
                input_tensor, cos_cache, sin_cache, output_tensor, start_pos, stream
            );
        } else {
            launch_rope_grouped<scalar_t, kPairsPerPack, false>(
                input_tensor, cos_cache, sin_cache, output_tensor, start_pos, stream
            );
        }
    }
}   //namespace

at::Tensor rope_optimized_cuda(
    const at::Tensor& input_tensor,
    const at::Tensor& cos_cache,
    const at::Tensor& sin_cache,
    int64_t start_pos,
    bool vectorized
) {
    c10::cuda::CUDAGuard device_guard(input_tensor.device());
    at::Tensor output_tensor = at::empty_like(input_tensor);

    if (input_tensor.numel() == 0) return output_tensor;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    switch (input_tensor.scalar_type()) {
        case at::kFloat:
            select_rope_kernel<float>(
                input_tensor, cos_cache, sin_cache, output_tensor, start_pos, vectorized, stream
            );
            break;
        case at::kHalf:
            select_rope_kernel<at::Half>(
                input_tensor, cos_cache, sin_cache, output_tensor, start_pos, vectorized, stream
            );
            break;
        case at::kBFloat16:
            select_rope_kernel<at::BFloat16>(
                input_tensor, cos_cache, sin_cache, output_tensor, start_pos, vectorized, stream
            );
            break;
        default:
            TORCH_CHECK(false, "unsupported RoPE dtype");
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output_tensor;
}