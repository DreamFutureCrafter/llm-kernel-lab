#include <torch/extension.h>
#include <ATen/ATen.h>
/*
1. 接收python tensor
2. 检查输入是否合法
3. 调用CUDA Launcher
4. 结果返回给python
*/
at::Tensor vector_add_cuda(const at::Tensor& input_a, const at::Tensor& input_b);

at::Tensor vector_add(const at::Tensor& input_a, const at::Tensor& input_b){
    TORCH_CHECK(input_a.is_cuda(), "input_a must be a CUDA tensor");
    TORCH_CHECK(input_b.is_cuda(), "input_b must be a CUDA tensor");
    TORCH_CHECK(input_a.device() == input_b.device(),"input_a and input_b must be on the same device");
    TORCH_CHECK(input_a.scalar_type() == at::kFloat,"input_a must use torch.float32");
    TORCH_CHECK(input_b.scalar_type() == at::kFloat,"input_b must use torch.float32");
    TORCH_CHECK(input_a.sizes() == input_b.sizes(),"input_a and input_b must have the same shape");
    TORCH_CHECK(input_a.is_contiguous(),"input_a must be contiguous");
    TORCH_CHECK(input_b.is_contiguous(),"input_b must be contiguous");

    return vector_add_cuda(input_a,input_b);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module){
    module.def("vector_add", &vector_add, "Vector addition implemented with CUDA");
}