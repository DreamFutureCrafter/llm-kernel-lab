1. 为什么当前版本要求 contiguous
如果 Tensor 不连续，相邻逻辑元素在物理内存中的位置可能并不相邻。当前 Kernel 没有读取 Tensor 的 stride 信息，因此只能处理 contiguous Tensor

2. 当前线程映射
一个线程负责一行：row = blockIdx.x * blockDim.x + threadIdx.x

3. softmax扩展调用链
用户 Python 代码
    ↓
llm_kernel_lab/ops.py
    ↓
rowwise_softmax()
    ↓
llm_kernel_lab/_C.so
    ↓
csrc/bindings.cpp（创建python扩展模块，把python中的函数名绑定到c++函数）
    ↓
csrc/softmax.cpp 中的 rowwise_softmax()
    ↓
csrc/softmax_kernel.cu 中的 rowwise_softmax_cuda()
    ↓
GPU 上的 rowwise_softmax_naive_kernel()
    ↓
返回 output Tensor

4. 算子中每个线程要对自己处理的一行遍历3次
- 寻找最大值（读一次input）
- 计算指数和（读一次input）
- 归一化并输出结果（读一次input，写一次output）
3次fp32读取 + 1次fp32写入

5. 当前算法问题
- 当 num_columns 很大时，相邻线程访问的地址相距很远，间隔地址访问影响读取速度（非合并访存）
- 并行度低，GPU 利用率低

6. C++ Wrapper 和 CUDA Launcher 的区别是什么？
- C++ Wrapper指cpp文件，编译工具是g++，主要检查输入合法性，PyBind11调用
- CUDA Launcher指cu文件，nvcc编译，分配输出、配置grid/block，启动kernel

7. CUDAGuard 的作用是什么？
- 确保自定义算子始终在输入张量所在的 GPU 上运行，并在结束后自动恢复原设备，避免多 GPU 环境下的设备错乱

8. 结果
Environment
-----------
PyTorch: 2.12.1+cu132
PyTorch CUDA: 13.2
GPU: NVIDIA GeForce RTX 4060 Laptop GPU
Compute capability: 8.9

           Shape     Implementation    Median (us)     P90 (us)         Rows/s     CV (%)    Speedup
--------------------------------------------------------------------------------------------------------
            1x17      torch.softmax         11.614       18.074      86101.435      26.44      1.000
            1x17      cuda_baseline         11.923       14.851      83868.303      18.96      0.974
          1x4096      torch.softmax         11.559       18.294      86513.331      45.12      1.000
          1x4096      cuda_baseline        284.129      291.928       3519.525       2.21      0.041
          32x128      torch.softmax         10.996       12.719    2910267.825      11.32      1.000
          32x128      cuda_baseline         22.835       24.091    1401345.331       4.44      0.482
          32x257      torch.softmax         11.217       14.659    2852822.880      43.60      1.000
          32x257      cuda_baseline         26.643       28.368    1201049.733       4.37      0.421
        128x1024      torch.softmax         10.649       11.974   12020133.656      15.41      1.000
        128x1024      cuda_baseline        240.021      247.782     533287.116       1.78      0.044
       4096x1024      torch.softmax        124.006      134.205   33030552.598       7.11      1.000
       4096x1024      cuda_baseline        668.054      718.369    6131237.309       3.46      0.186

Speedup is calculated as torch latency / CUDA baseline latency.
A speedup below 1.0 means the CUDA baseline is slower than torch.softmax.