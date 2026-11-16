#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <ATen/cuda/CUDAContext.h>

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <cuda_runtime.h>
#include <math_constants.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <algorithm>
#include <vector>
#include <type_traits>


namespace {

constexpr int kWarpSize = 32;
constexpr int kNumWarps = 8;
constexpr int kThreads = kWarpSize * kNumWarps; //每个block中线程总数

constexpr int kTileTokens = 64;     //每次处理64个token的KV
constexpr int kMaxHeadDim = 256;    //允许的最大head_dim，要把Q和output写入寄存器，需要规定上限
constexpr int kValuesPerLane = kMaxHeadDim / kWarpSize; //256/32=8，每个线程负责8个元素（1个寄存器4 Byte）
constexpr int kMaxSplits = 32;      //序列最多切成32段

// 每次 launch 携带最多 32 个请求的长度。
constexpr int64_t kRequestsPerLaunch = 32;

struct RequestLengths {
    int64_t num_kv_heads;
    int64_t group_size;         //多少个 Q Head 共享同一个 KV Head
    int64_t values[kRequestsPerLaunch];
};

__device__ __forceinline__ float warp_sum(float value) {        //warp归约求和
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffffu, value, offset);
    }
    return __shfl_sync(0xffffffffu, value, 0);
}

__device__ __forceinline__ float warp_max(float value) {        //warp内求最大值
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        value = fmaxf(
            value,
            __shfl_down_sync(0xffffffffu, value, offset)
        );
    }
    return __shfl_sync(0xffffffffu, value, 0);
}

// 每个 block 处理一个 head 的一个序列分段。
// 分段内部使用 Online Softmax，并将 QK、Softmax、PV 融合。
template <typename scalar_t, typename LengthInfo>
__global__ void decode_online_partial_kernel(
    const scalar_t* query_pointer,
    const scalar_t* key_pointer,
    const scalar_t* value_pointer,
    scalar_t* output_pointer,
    float* partial_output_pointer,
    float* partial_stats_pointer,
    //int64_t num_heads,
    int64_t num_query_heads,
    int head_dim,
    int64_t capacity,       //KVcache预分配的最大容量
    //int64_t valid_length,
    LengthInfo length_info, //当前请求的有效 Token 长度（表）
    int num_splits,         //当前序列切为几段，也就是每个head分给几个block
    float scale             //缩放系数
) {
//线程定位
    const int lane = threadIdx.x % kWarpSize;       //warp内部线程编号，用于归约
    const int warp_index = threadIdx.x / kWarpSize; //warp在block中的编号

// block工作范围，定位负责哪个batch，哪个head
    const int64_t row_index = blockIdx.x / num_splits;  //行号(针对Q，Q只有1个token)，目前处理的是哪个batch中哪个head，对应的任务编号(0,batch*head-1)
    const int split_index = blockIdx.x % num_splits;    //分块编号（列），代表当前block处理的是这一行的第几个片段
    
    const int64_t batch_index = row_index / num_query_heads;  //行号中解析出当前是第几个batch
    const int64_t query_head_index = row_index % num_query_heads;   //Q的head编号
    //const int64_t head_index = row_index % num_heads;   //head编号

    int64_t kv_head_index = query_head_index;
    int64_t num_kv_heads = num_query_heads;
    int64_t valid_length;
    
    //判断使用MHA，还是GQA，并决定如何获取KV Head和长度
    if constexpr (std::is_same_v<LengthInfo, RequestLengths>) { 
        num_kv_heads = length_info.num_kv_heads;
        kv_head_index = query_head_index / length_info.group_size;
        valid_length = length_info.values[batch_index];
    } else {
        valid_length = length_info;
    }

    // 平衡划分：不能整除时，各段长度最多相差 1。
    const int64_t segment_begin = valid_length * split_index / num_splits; //处理片段的起始位置
    const int64_t segment_end = valid_length * (split_index + 1) / num_splits;
    
    // 内存地址
    const int64_t query_offset = row_index * head_dim;  //Q的形状是[B,1,H,D]，展平后一行占D个元素，所以 行号*D 作为偏移量
    const int64_t cache_row_offset = (batch_index * capacity * num_kv_heads  + kv_head_index) * head_dim;
    const int64_t token_stride = num_kv_heads * head_dim;

    // 先保存 scores，之后原地改写成当前 tile 的未归一化权重。
    __shared__ float tile_weights[kTileTokens];

    // [0] 当前 tile 的最大值，[1] 当前 tile 的指数和。
    __shared__ float tile_statistics[2];

    // 最后用于合并 8 个 warp 对输出向量的部分累加。
    __shared__ float warp_outputs[kNumWarps][kMaxHeadDim];

    float query_values[kValuesPerLane];
    float output_values[kValuesPerLane];

    #pragma unroll  //把当前head中的Q向量读进寄存器，把输出累加器清零
    for (int item = 0; item < kValuesPerLane; ++item) {
        const int dimension = lane + item * kWarpSize;

        query_values[item] = dimension < head_dim
            ? static_cast<float>(query_pointer[query_offset + dimension])
            : 0.0f;

        output_values[item] = 0.0f;
    }

    float running_max = -CUDART_INF_F;
    float running_sum = 0.0f;
    
    for (int64_t tile_begin = segment_begin; tile_begin < segment_end; tile_begin += kTileTokens) {
        const int64_t remaining = segment_end - tile_begin;
        const int tile_count = remaining < kTileTokens ? static_cast<int>(remaining) : kTileTokens;//等价于min(remaining,kTileTokens)

        // 1. 一个 warp 计算一个 token 的 QK 分数。
        for (int tile_index = warp_index; tile_index < tile_count; tile_index += kNumWarps) {
            const int64_t token_index = tile_begin + tile_index;
            const int64_t key_offset = cache_row_offset + token_index * token_stride;

            float score = 0.0f;

            #pragma unroll  //计算当前 Q 向量与某个 K 向量的点积，每个线程负责8个元素
            for (int item = 0; item < kValuesPerLane; ++item) {
                const int dimension = lane + item * kWarpSize;  //warp合并访存

                if (dimension < head_dim) {
                    const float key_value = static_cast<float>(key_pointer[key_offset + dimension]);
                    score = fmaf(query_values[item], key_value, score);     //QK点积，计算注意力分数
                }
            }

            score = warp_sum(score);    //warp内部归约

            if (lane == 0) {
                tile_weights[tile_index] = score * scale;
            }
        }

        __syncthreads();

        // 2. 第一个 warp 计算当前 tile 的 max、exp 和 sum。
        if (warp_index == 0) {
            float local_max = -CUDART_INF_F;

            for (int tile_index = lane; tile_index < tile_count; tile_index += kWarpSize) {
                local_max = fmaxf(local_max, tile_weights[tile_index]);
            }

            const float tile_max = warp_max(local_max);
            float local_sum = 0.0f;

            for (int tile_index = lane; tile_index < tile_count; tile_index += kWarpSize) {
                const float weight = expf(tile_weights[tile_index] - tile_max);
                tile_weights[tile_index] = weight;
                local_sum += weight;
            }

            const float tile_sum = warp_sum(local_sum);

            if (lane == 0) {
                tile_statistics[0] = tile_max;
                tile_statistics[1] = tile_sum;
            }
        }

        __syncthreads();

        // 3. 将旧状态和当前 tile 统一到新的最大值尺度。
        const float tile_max = tile_statistics[0];
        const float tile_sum = tile_statistics[1];

        const float new_max = fmaxf(running_max, tile_max);
        const float old_scale = expf(running_max - new_max);
        const float tile_scale = expf(tile_max - new_max);

        #pragma unroll
        for (int item = 0; item < kValuesPerLane; ++item) {
            output_values[item] *= old_scale;
        }

        running_sum = running_sum * old_scale + tile_sum * tile_scale;//更新Online Softmax分母
        running_max = new_max;  //更新累计状态

        // 4. 8 个 warp 分担 token 方向的 PV 累加。
        for (int tile_index = warp_index; tile_index < tile_count; tile_index += kNumWarps) {
            const int64_t token_index = tile_begin + tile_index;
            const int64_t value_offset = cache_row_offset + token_index * token_stride;

            const float weight = tile_weights[tile_index] * tile_scale;

            #pragma unroll
            for (int item = 0; item < kValuesPerLane; ++item) {
                const int dimension = lane + item * kWarpSize;

                if (dimension < head_dim) {
                    const float value = static_cast<float>(value_pointer[value_offset + dimension]);
                    output_values[item] = fmaf(weight, value, output_values[item]); //fmaf乘加融合
                }
            }
        }

        // 确保所有 warp 读完当前 tile，再允许下一轮覆盖 shared memory。
        __syncthreads();
    }

    // 5. 将各 warp 的部分输出写入 shared memory
    #pragma unroll
    for (int item = 0; item < kValuesPerLane; ++item) {
        const int dimension = lane + item * kWarpSize;

        if (dimension < head_dim) {
            warp_outputs[warp_index][dimension] = output_values[item];
        }
    }

    __syncthreads();

    //把一个 Block 内 8 个 Warp 的局部 Attention 输出合并，然后决定直接输出，还是留给后续 Split Merge
    const int dimension = threadIdx.x;  //每个线程负责输出向量(head)的一个维度
    
    if (dimension < head_dim) {
        float combined_output = 0.0f;
        #pragma unroll
        for (int source_warp = 0; source_warp < kNumWarps; ++source_warp) {
            combined_output += warp_outputs[source_warp][dimension];
        }

        if (num_splits == 1) {
            // 一个分段时，直接归一化并输出，不需要全局中间缓冲。
            output_pointer[row_index * head_dim + dimension] = 
                static_cast<scalar_t>(combined_output / running_sum);
        } else {
            const int64_t partial_row = row_index * num_splits + split_index;
            partial_output_pointer[partial_row * head_dim + dimension] = combined_output;
        }
    }
    //保存当前 Split 的 Online Softmax 统计量，供后续 Merge Kernel 合并不同 Split 的结果
    if (num_splits > 1 && threadIdx.x == 0) {
        const int64_t partial_row = row_index * num_splits + split_index;

        partial_stats_pointer[partial_row * 2] = running_max;
        partial_stats_pointer[partial_row * 2 + 1] = running_sum;
    }
}


// 合并同一个 batch/head 的多个分段。
// partial_output 保存未归一化的 u，stats 保存 m 和 l。
template <typename scalar_t>
__global__ void decode_online_merge_kernel(
    const float* partial_output_pointer,    //输出向量，每个 Split 计算出来的加权 V 累加结果，也就是u
    const float* partial_stats_pointer,     //存放每个 Split 的两个 Softmax 统计量，偶数最大值m，奇数指数权重和l
    scalar_t* output_pointer,
    int head_dim,
    int num_splits
) {
    const int64_t row_index = blockIdx.x;   //一个block负责合并一个Q head (Batch, Head)

    __shared__ float split_weights[kMaxSplits];

    if (threadIdx.x < kWarpSize) {
        const int split_index = threadIdx.x;
        const int64_t partial_row = row_index * num_splits + split_index;   //把（row_index,split_index）展平为一维编号

        const float segment_max = split_index < num_splits
            ? partial_stats_pointer[partial_row * 2]
            : -CUDART_INF_F;

        const float global_max = warp_max(segment_max);

        const float scale = split_index < num_splits        //全局缩放系数
            ? expf(segment_max - global_max)
            : 0.0f;

        const float denominator_term = split_index < num_splits //当前 Split 对最终 Softmax 分母的贡献
            ? partial_stats_pointer[partial_row * 2 + 1] * scale
            : 0.0f;

        const float global_sum = warp_sum(denominator_term);    //全局指数和

        if (split_index < num_splits) {
            split_weights[split_index] = scale / global_sum;
        }
    }

    __syncthreads();

    const int dimension = threadIdx.x;

    if (dimension < head_dim) {
        float output_value = 0.0f;

        for (int split_index = 0; split_index < num_splits; ++split_index) {    
            const int64_t partial_row = row_index * num_splits + split_index;

            output_value = fmaf(
                partial_output_pointer[partial_row * head_dim + dimension],
                split_weights[split_index],
                output_value
            );
        }

        output_pointer[row_index * head_dim + dimension] =
            static_cast<scalar_t>(output_value);
    }
}

}  // namespace

template <typename LengthInfo>
static at::Tensor launch_decode_online(
    const at::Tensor& query_tensor,
    const at::Tensor& key_cache,
    const at::Tensor& value_cache,
    LengthInfo length_info,
    int64_t num_splits
) {
    c10::cuda::CUDAGuard device_guard(query_tensor.device());

    auto output_tensor = at::empty_like(query_tensor);

    if (query_tensor.size(0) == 0) {
        return output_tensor;
    }

    const int64_t num_query_heads = query_tensor.size(2);
    const int head_dim = static_cast<int>(query_tensor.size(3));
    const int64_t num_rows = query_tensor.size(0) * num_query_heads;
    const int64_t capacity = key_cache.size(1);

    TORCH_CHECK(
        num_rows <= std::numeric_limits<int>::max() / num_splits,
        "online attention grid is too large"
    );

    at::Tensor partial_output;
    at::Tensor partial_stats;

    float* partial_output_pointer = nullptr;
    float* partial_stats_pointer = nullptr;

    if (num_splits > 1) {
        const auto float_options = query_tensor.options().dtype(at::kFloat);

        partial_output = at::empty(
            {num_rows, num_splits, head_dim}, float_options
        );

        partial_stats = at::empty(
            {num_rows, num_splits, 2}, float_options
        );

        partial_output_pointer = partial_output.data_ptr<float>();
        partial_stats_pointer = partial_stats.data_ptr<float>();
    }

    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const int split_count = static_cast<int>(num_splits);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half,
        at::ScalarType::BFloat16,
        query_tensor.scalar_type(),
        "decode_attention_online_cuda",
        [&] {
            decode_online_partial_kernel<scalar_t, LengthInfo>
                <<<static_cast<int>(num_rows * num_splits), kThreads, 0, stream>>>(
                    query_tensor.data_ptr<scalar_t>(),
                    key_cache.data_ptr<scalar_t>(),
                    value_cache.data_ptr<scalar_t>(),
                    output_tensor.data_ptr<scalar_t>(),
                    partial_output_pointer,
                    partial_stats_pointer,
                    num_query_heads,
                    head_dim,
                    capacity,
                    length_info,
                    split_count,
                    scale
                );

            C10_CUDA_KERNEL_LAUNCH_CHECK();

            if (num_splits > 1) {
                decode_online_merge_kernel<scalar_t>
                    <<<static_cast<int>(num_rows), kThreads, 0, stream>>>(
                        partial_output_pointer,
                        partial_stats_pointer,
                        output_tensor.data_ptr<scalar_t>(),
                        head_dim,
                        split_count
                    );

                C10_CUDA_KERNEL_LAUNCH_CHECK();
            }
        }
    );

    return output_tensor;
}

at::Tensor decode_attention_online_cuda(
    const at::Tensor& query_tensor,
    const at::Tensor& key_cache,
    const at::Tensor& value_cache,
    int64_t valid_length,
    int64_t num_splits
) {
    
    return launch_decode_online(
        query_tensor,
        key_cache,
        value_cache,
        valid_length,
        num_splits
    );
}

// Day 18 的公开 CUDA 入口：每个请求有自己的长度，多个 Q head 共享 KV。
at::Tensor decode_attention_gqa_cuda(
    const at::Tensor& query_tensor,
    const at::Tensor& key_cache,
    const at::Tensor& value_cache,
    const at::Tensor& valid_lengths,
    int64_t num_splits
) {
    c10::cuda::CUDAGuard device_guard(query_tensor.device());

    const int64_t batch_size = query_tensor.size(0);

    if (batch_size == 0) {
        return at::empty_like(query_tensor);
    }

    const auto* lengths = valid_lengths.data_ptr<int64_t>();
    std::vector<at::Tensor> outputs;

    for (int64_t begin = 0; begin < batch_size; begin += kRequestsPerLaunch) {
        const int64_t count =
            std::min(kRequestsPerLaunch, batch_size - begin);

        RequestLengths metadata{};
        metadata.num_kv_heads = key_cache.size(2);
        metadata.group_size = query_tensor.size(2) / metadata.num_kv_heads;

        std::copy_n(lengths + begin, count, metadata.values);

        auto output = launch_decode_online(
            query_tensor.narrow(0, begin, count),
            key_cache.narrow(0, begin, count),
            value_cache.narrow(0, begin, count),
            metadata,
            num_splits
        );

        if (count == batch_size) {
            return output;
        }

        outputs.push_back(output);
    }

    return at::cat(outputs, 0);
}