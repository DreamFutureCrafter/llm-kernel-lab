# 项目代码主要函数列表

## 1. 两条调用路线

CUDA：

Python API → C++ 输入检查 → CUDA Launcher → GPU Kernel

Triton：

Python API → Python 输入检查 → Triton JIT / Launcher → GPU Kernel

## 2. 公开算子接口

| 功能 | 入口 | 文件 |
| Vector Add | vector_add | llm_kernel_lab/ops.py |
| Softmax 基础版 | rowwise_softmax | llm_kernel_lab/ops.py |
| Softmax Block 版 | rowwise_softmax_block | llm_kernel_lab/ops.py |
| Softmax Warp 版 | rowwise_softmax_warp | llm_kernel_lab/ops.py |
| Softmax 自动选择 | rowwise_softmax_auto | llm_kernel_lab/ops.py |
| Softmax Triton | rowwise_softmax_triton | llm_kernel_lab/triton_ops.py |
| RMSNorm Block | rms_norm_block | llm_kernel_lab/ops.py |
| RMSNorm Warp / 向量化 | rms_norm_warp | llm_kernel_lab/ops.py |
| RMSNorm Triton | rms_norm_triton | llm_kernel_lab/triton_rmsnorm.py |
| Add + RMSNorm 未融合对照 | add_rms_norm_unfused | llm_kernel_lab/fusion.py |
| Add + RMSNorm CUDA 融合 | fused_add_rms_norm | llm_kernel_lab/fusion.py |
| Add + RMSNorm Triton 融合 | fused_add_rms_norm_triton | llm_kernel_lab/triton_rmsnorm.py |

## 3. 正确性参考

| 入口 | 文件 |
| stable_softmax_reference | llm_kernel_lab/reference.py |
| rms_norm_reference | llm_kernel_lab/reference.py |
| fused_add_rms_norm_reference | llm_kernel_lab/fusion.py |

融合参考规则：
FP32 相加 → 输入 dtype 舍入 → FP32 RMSNorm。

## 4. CUDA 源码位置

| 功能 | C++ 检查 | CUDA 实现 |
| Vector Add | csrc/vector_add.cpp | csrc/vector_add_kernel.cu |
| Softmax | csrc/softmax.cpp | csrc/softmax_kernel.cu |
| RMSNorm | csrc/rmsnorm.cpp | csrc/rmsnorm_kernel.cu |
| 融合 RMSNorm | csrc/fused_rmsnorm.cpp | csrc/fused_rmsnorm_kernel.cu |

公共绑定：csrc/bindings.cpp
公共声明：csrc/ops.h

## 5. 参数含义

- input_tensor：当前算子的输入。
- residual：要相加的残差分支。
- weight：最后一维上的缩放权重。
- epsilon：数值稳定项。
- vectorized：请求 CUDA 向量化路径，条件不满足时可回退。
- cache_values：请求 CUDA 缓存路径，行宽超过限制时回退。
- num_warps：Triton 每个 Program 使用的 Warp 数。

融合返回顺序：

output_tensor, residual_output

## 6. 公共验证与计时

| 入口 | 用途 | 文件 |
|---|---|---|
| assert_tensors_close | 按 dtype 容差比较输出 | llm_kernel_lab/validation.py |
| tensor_error_metrics | 记录误差 | llm_kernel_lab/validation.py |
| benchmark_cuda_callable | 重复 CUDA Event 测量 | benchmarks/benchmark_utils.py |
| collect_environment_metadata | 收集环境信息 | benchmarks/benchmark_utils.py |
| save_json | 保存原始结果 | benchmarks/benchmark_utils.py |

## 7. 当前阶段实验入口

- benchmarks/bench_fused_rmsnorm.py：Day 10 CUDA 融合对照。
- benchmarks/bench_rmsnorm_triton.py：Day 11 CUDA / Triton 对照。
- scripts/profile_rmsnorm.py：单独 CUDA RMSNorm 分析。
- scripts/profile_fused_rmsnorm.py：Day 10 CUDA 融合分析。
- scripts/profile_rmsnorm_triton.py：Day 11 CUDA / Triton 分析。

## 8. 查问题的顺序

接口或参数错误：
先看 Python API 与输入检查。

数值错误：
先看 reference、dtype 转换、归约分母与 mask。

性能错误：
先看原始 benchmark、波动与测试条件，
再看 Nsight 时间线和资源使用。

构建错误：
查看 scripts/build_extension.sh 生成的日志。

Triton 编译错误：
查看首次调用时的编译异常；不需要重新编译 C++ 扩展。