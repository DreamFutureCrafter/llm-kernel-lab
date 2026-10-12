#include <torch/extension.h>
#include <cmath>
#include "ops.h"

at::Tensor rms_norm_block_cuda(const at::Tensor& input_tensor,const at::Tensor& weight,double epsilon);
at::Tensor rms_norm_warp_cuda(const at::Tensor& input_tensor,const at::Tensor& weight,double epsilon, bool vectorized);

namespace{
    void check_rms_norm_input(const at::Tensor& input_tensor, const at::Tensor& weight, double epsilon){
        TORCH_CHECK(input_tensor.is_cuda(),"input_tensor must be a CUDA tensor");
        TORCH_CHECK(input_tensor.dim() >= 1,"input_tensor must have at least one dimension");
        const auto dtype = input_tensor.scalar_type();
        TORCH_CHECK(dtype == at::kFloat || dtype == at::kHalf || dtype == at::kBFloat16,"input_tensor must use float32, float16 or bfloat16");
        TORCH_CHECK(input_tensor.is_contiguous(),"input_tensor must be contiguous");
        TORCH_CHECK(input_tensor.size(-1) > 0,"hidden size must be positive");
        TORCH_CHECK(weight.is_cuda(),"weight must be a CUDA tensor");
        TORCH_CHECK(weight.device() == input_tensor.device(),"weight and input_tensor must be on the same device");
        TORCH_CHECK(weight.dim() == 1,"weight must be one-dimensional");
        TORCH_CHECK(weight.scalar_type() == dtype,"weight and input_tensor must have the same dtype");
        TORCH_CHECK(weight.is_contiguous(),"weight must be contiguous");
        TORCH_CHECK(weight.numel() == input_tensor.size(-1),"weight size must equal input hidden size");
        const float epsilon_float = static_cast<float>(epsilon);
        TORCH_CHECK(std::isfinite(epsilon) && epsilon > 0.0 && std::isfinite(epsilon_float) && epsilon_float > 0.0f, "epsilon must be finite and positive in FP32");
    }
}

at::Tensor rms_norm_block(const at::Tensor& input_tensor, const at::Tensor& weight, double epsilon){
    check_rms_norm_input(input_tensor, weight, epsilon);
    return rms_norm_block_cuda(input_tensor, weight, epsilon);
}

at::Tensor rms_norm_warp(const at::Tensor& input_tensor, const at::Tensor& weight, double epsilon, bool vectorized) {
    check_rms_norm_input(input_tensor, weight, epsilon);
    return rms_norm_warp_cuda(input_tensor, weight, epsilon, vectorized);
}