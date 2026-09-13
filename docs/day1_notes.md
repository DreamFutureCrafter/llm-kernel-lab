## 1. Why use a separate repository?
- 基础练习和正式项目的目标不同，因此应该使用独立仓库。
- 之前的基础练习主要用于学习单个 CUDA 概念，例如线程索引、Grid/Block 组织、Shared Memory、Reduction 和 Warp Shuffle。代码通常比较独立，重点是验证某个知识点，不一定具备完整的项目结构、稳定接口、自动化测试和性能报告。
- `llm-kernel-lab` 则是一个长期维护的正式项目。它不仅需要实现 CUDA Kernel，还需要形成完整的工程链路

## 2. PyTorch CUDA Runtime and system nvcc
- PyTorch CUDA Runtime 和系统 nvcc 都与 CUDA 有关，但承担的职责不同。
- PyTorch CUDA Runtime负责运行 PyTorch 已经编译好的 CUDA 算子
- 系统 nvcc负责编译我们自己编写的 CUDA 算子

## 3. Why write a PyTorch reference first?
PyTorch Reference 是 CUDA 和 Triton 实现的正确性标准，也是后续性能比较的基线。

## 4. RMSNorm 与 LayerNorm 的区别
LayerNorm 会先减去均值：x-mean(x)然后再根据方差归一化。
RMSNorm 不减均值，只根据输入平方值的均方根进行缩放。因此它的核心 Reduction 只需要统计：sum(x * x)

## 5. FP32 accumulation

为了减少计算中的舍入误差，所以中间转为fp32提升计算精度，输出时再转为fp16

## 6. Irregular shapes
测试 17、257、1025 等不规则尺寸，是为了验证 Kernel 在数据长度不能被线程数、Warp 大小或向量宽度整除时仍然正确。

## 7. Current environment

- GPU: NVIDIA GeForce RTX 4060 Laptop GPU
- Compute capability: 8.9
- GPU memory: 8.00 GiB
- Multiprocessor count: 24
- Python: Python 3.11
- PyTorch: 2.12.1+cu132
- PyTorch CUDA: 13.2
- CUDA available: True
- System nvcc: CUDA 13.3
- GCC/G++: g++ 13.3.0（Ubuntu 13.3.0-6ubuntu2~24.04.1）
- Triton: 3.7.1