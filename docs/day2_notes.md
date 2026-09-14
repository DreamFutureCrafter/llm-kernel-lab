# Project Day 2 Notes

## 1. Extension call chain
分两条路线看：编译和调用
- 编译
pyproject.toml
      ↓
确定使用 setuptools 构建
      ↓
setup.py
      ↓
CUDAExtension 找到两个源文件
      ├── csrc/vector_add.cpp
      └── csrc/vector_add_kernel.cu
      ↓
g++ 编译 .cpp
nvcc 编译 .cu
      ↓
Ninja 链接
      ↓
生成 llm_kernel_lab/_C...so

- 调用
用户代码
    ↓
llm_kernel_lab/__init__.py
    ↓
llm_kernel_lab/ops.py
    ↓
llm_kernel_lab/_C...so
    ↓
csrc/vector_add.cpp 中的 vector_add()
    ↓
csrc/vector_add.cu 中的 vector_add_cuda()
    ↓
GPU 上的 vector_add_kernel()
    ↓
返回 output Tensor

__init__.py 只负责公开 Python API；
ops.py 延迟导入 _C；
_C.so 是编译后的 Python 扩展模块；
PYBIND11_MODULE 将 C++ vector_add 暴露给 Python。

## 2. Role of the C++ binding
C++ Binding 指的是 csrc/vector_add.cpp，它是 Python 和 CUDA 之间的"中间层"。
- 接收Python 传来的 at::Tensor。
- 检查输入的合法性（设备、dtype、形状、内存布局）。
- 转发调用 CUDA Launcher，并把结果返回给 Python。

## 3. Empty tensors
因为 CUDA 的 kernel 启动要求 grid 中 block 数量至少为 1。如果启动时传入 0 个 block，CUDA 会直接报错

## 4. Contiguous tensors
- shape：张量大小(逻辑尺寸)
- stride：当前元素移动到下一个元素时，内存需要跳过多少个元素（逻辑索引到物理存储的映射）
- contiguous：张量的元素在内存按“行优先”顺序紧密排列，就称连续
因为vector add中是按索引顺序一一对应相加，所以必须保证张量连续才能得到正确结果

## 5. CUDA streams
自定义 Kernel 必须使用 PyTorch 当前 Stream，因为：
- 用户可能在自定义流中调用，如果 kernel 用了默认流，会破坏执行顺序。
- PyTorch 内部可能使用非默认流，kernel 必须与之保持一致。
- 多流并行时，写死默认流可能破坏当前流上的依赖顺序、产生数据竞争，或者引入不必要的跨流同步，从而影响正确性和并发性能。

## 6. CUDA device guard
CUDAGuard 是一个 RAII 工具（把资源的生命周期绑定到对象的生命周期上），保证在其作用域内，CUDA 的"当前设备"与指定设备一致。它在构造时切换到目标设备，析构时自动恢复原设备。

## 7. Build isolation
--no-build-isolation 让构建过程使用当前环境已有的包（包括 PyTorch），而不是 pip 临时创建一个隔离的、只有最小依赖的构建环境。

## 8. CUDA version warning
- PyTorch CUDA Runtime: 13.2
- System default CUDA Toolkit: 13.3
- Project CUDA Toolkit: 13.2.2
- Project nvcc: 13.2.86
- Host compiler: g++ 13.3.0
- GPU architecture target: sm_89

The first build using the system-default CUDA 13.3 failed.
The retained terminal output does not contain the first compiler
error, so the exact root cause cannot be confirmed from this log.

CUDA Toolkit 13.2 was installed alongside CUDA 13.3. The successful
build explicitly used:
CUDA_HOME=/usr/local/cuda-13.2
PATH=/usr/local/cuda-13.2/bin:$PATH

The remaining warning was:

There are no g++ version bounds defined for CUDA version 13.2

This means PyTorch does not define an explicit supported g++ version
range for CUDA 13.2. It did not prevent the extension from compiling
successfully with g++ 13.3.

## 9. Generated extension
~/projects/llm-kernel-lab/llm_kernel_lab/_C.cpython-311-x86_64-linux-gnu.so


## 10. Test result

记录：
- Vector Add tests:11 passed in 4.45s
- Total project tests:20 passed in 2.74s