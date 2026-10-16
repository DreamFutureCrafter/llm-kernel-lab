#include <torch/extension.h>
#include <cmath>
#include <tuple>

#include "ops.h"

std::tuple<at::Tensor, at::Tensor> fused_add_rms_norm_cuda(
    const at::Tensor& input_tensor,
    const at::Tensor& residual,
    const at::Tensor& weight,
    double epsilon,
    bool cache_values
);
std::tuple<at::Tensor, at::Tensor> fused_add_rms_norm(
    const at::Tensor& input_tensor,
    const at::Tensor& residual,
    const at::Tensor& weight,
    double epsilon,
    bool cache_values
) {
    TORCH_CHECK(input_tensor.is_cuda(),"input_tensor must be a CUDA tensor");
    TORCH_CHECK(input_tensor.dim() >= 1,"input_tensor must have at least one dimension");
    const auto dtype = input_tensor.dtype();
    TORCH_CHECK(dtype == at::kFloat || dtype == at::kHalf || dtype == at::kBFloat16,"input_tensor must use float32, float16 or bfloat16");
    TORCH_CHECK(input_tensor.is_contiguous(),"input_tensor must be contiguous");

    TORCH_CHECK(input_tensor.size(-1) > 0,"hidden size must be positive");
    TORCH_CHECK(residual.is_cuda(),"residual must be a CUDA tensor");
    TORCH_CHECK(residual.device() == input_tensor.device(),"residual and input_tensor must be on the same device");
    TORCH_CHECK(residual.dtype() == dtype,"residual and input_tensor must have the same dtype");
    TORCH_CHECK(residual.sizes() == input_tensor.sizes(),"residual and input_tensor must have the same shape");
    TORCH_CHECK(residual.is_contiguous(),"residual must be contiguous");

    TORCH_CHECK(weight.is_cuda(),"weight must be a CUDA tensor");
    TORCH_CHECK(weight.device() == input_tensor.device(), "weight and input_tensor must be on the same device");
    TORCH_CHECK(weight.scalar_type() == dtype,"weight and input_tensor must have the same dtype");
    TORCH_CHECK(weight.dim() == 1,"weight must be one-dimensional");
    TORCH_CHECK(weight.numel() == input_tensor.size(-1), "weight size must equal input hidden size");
    TORCH_CHECK(weight.is_contiguous(),"weight must be contiguous");
    
    TORCH_CHECK(
        !input_tensor.requires_grad() &&
        !residual.requires_grad() &&
        !weight.requires_grad(),
        "fused_add_rms_norm is forward-only"
    );

    const float epsilon_float = static_cast<float>(epsilon);

    TORCH_CHECK(
        std::isfinite(epsilon) &&
        epsilon > 0.0 &&
        std::isfinite(epsilon_float) &&
        epsilon_float > 0.0f,
        "epsilon must be finite and positive in FP32"
    );

    return fused_add_rms_norm_cuda(
        input_tensor,
        residual,
        weight,
        epsilon,
        cache_values
    );
}