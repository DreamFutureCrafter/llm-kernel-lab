#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace{
    __global__ void vector_add_kernel(const float* input_a, const float* input_b, float* output, int64_t num_elements){
        const int64_t index = static_cast<int64_t>(blockDim.x) * blockIdx.x + threadIdx.x;      //blockidx等都是int32，转换为64以防处理大张量导致溢出
        if (index < num_elements){
            output[index] = input_a[index] + input_b[index];
        }
    }
}

at::Tensor vector_add_cuda(const at::Tensor& input_a, const at::Tensor& input_b){       //用&引用的方法来传递大对象，避免复制；也可以用指针，但是可以
    c10::cuda::CUDAGuard device_guard(input_a.device());
    
    at::Tensor output = at::empty_like(input_a);

    const int64_t num_elements = input_a.numel();
    if (num_elements == 0) return output;           //如果tensor元素数量为0，block=0启动kernel 非法，所以要提前返回

    constexpr int threads_per_block = 256;
    const int blocks = static_cast<int>((num_elements + threads_per_block -1) / threads_per_block);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();     //获取当前使用的cuda stream，确保自定义kernel提交到正确的stream上执行

    vector_add_kernel<<<blocks, threads_per_block, 0 , stream>>>(input_a.data_ptr<float>(), input_b.data_ptr<float>(), output.data_ptr<float>(), num_elements);

    C10_CUDA_KERNEL_LAUNCH_CHECK();     //检查cuda kernel启动是否出错

    return output;
}
