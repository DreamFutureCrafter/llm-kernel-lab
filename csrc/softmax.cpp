#include <torch/extension.h>
#include "ops.h"

/*
python -> rowwise_softmax() ->  rowwise_softmax_cuda() -> rowwise_softmax_naive_kernel()
*/

at::Tensor rowwise_softmax_cuda(const at::Tensor& input_tensor);
at::Tensor rowwise_softmax_block_cuda(const at::Tensor& input_tensor);
at::Tensor rowwise_softmax_warp_cuda(const at::Tensor& input_tensor);

namespace {
    void check_softmax_input(const at::Tensor& input_tensor){
        TORCH_CHECK(input_tensor.is_cuda(),"input_tensor must be a CUDA tensor");
        TORCH_CHECK(input_tensor.dim() >= 1, "input_tensor must have at least one dimension");
        TORCH_CHECK(input_tensor.scalar_type() == at::kFloat,"input_tensor must use torch.float32");
        TORCH_CHECK(input_tensor.is_contiguous(),"input_tensor must be contiguous");
    }
}

at::Tensor rowwise_softmax(const at::Tensor& input_tensor){
    check_softmax_input(input_tensor);
    return rowwise_softmax_cuda(input_tensor);
}

at::Tensor rowwise_softmax_block(const at::Tensor& input_tensor){
    check_softmax_input(input_tensor);
    return rowwise_softmax_block_cuda(input_tensor);
}

at::Tensor rowwise_softmax_warp(const at::Tensor& input_tensor){
    check_softmax_input(input_tensor);
    return rowwise_softmax_warp_cuda(input_tensor);
}