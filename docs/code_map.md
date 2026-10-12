# Code Map

This document records the major project entry points.
It intentionally excludes small local helper functions.

## Runtime call chain

```text
Python API
    ↓
C++ validation wrapper
    ↓
CUDA launcher
    ↓
CUDA kernel
```

Public Python API
Function	                    File	                            Purpose
vector_add	              llm_kernel_lab/ops.py	             FP32 CUDA vector addition
rowwise_softmax	          llm_kernel_lab/ops.py	        Stable Softmax over the final dimension
rowwise_softmax_block     llm_kernel_lab/ops.py         Block Softmax (one block processes one row)
rowwise_softmax_warp      llm_kernel_lab/ops.py         warp softmax (one to one)
stable_softmax_reference  llm_kernel_lab/reference.py           PyTorch Softmax reference
rms_norm_reference        llm_kernel_lab/reference.py           PyTorch RMSNorm reference


Validation infrastructure
Function	                     File	                            Purpose
tensor_error_metrics	llm_kernel_lab/validation.py	Calculate numerical error metrics
assert_tensors_close	llm_kernel_lab/validation.py	Compare custom and reference outputs


Benchmark infrastructure
Function	                            File	                            Purpose
benchmark_cuda_callable         benchmarks/benchmark_utils.py	    Repeated CUDA Event timing
collect_environment_metadata	benchmarks/benchmark_utils.py   	Record benchmark environment
save_json	                    benchmarks/benchmark_utils.py	    Save benchmark results


Vector Add
Function	                            File	                            Purpose
vector_add	                        csrc/vector_add.cpp	                Validate inputs
vector_add_cuda	                    csrc/vector_add_kernel.cu	        Launch the CUDA kernel
vector_add_kernel	                csrc/vector_add_kernel.cu	        Execute Vector Add on GPU


Row-wise Softmax
Function	                            File	                                Purpose
rowwise_softmax	                    csrc/softmax.cpp	                Validate Softmax inputs
rowwise_softmax_cuda	            csrc/softmax_kernel.cu	            Configure and launch the kernel
rowwise_softmax_naive_kernel	    csrc/softmax_kernel.cu	            One-thread-per-row CUDA baseline
rowwise_softmax_block_cuda          csrc/softmax_kernel.cu              Configure and launch the kernel
rowwise_softmax_block_kernel        csrc/softmax_kernel.cu              One-block-per-row CUDA optimization
rowwise_softmax_warp_kernel         csrc/softmax_kernel.cu
rowwise_softmax_warp_cuda           csrc/softmax_kernel.cu 
rowwise_softmax_auto	            csrc/softmax_kernel.cu              final api
rowwise_softmax_triton              llm_kernel_lab/triton_ops           

RMS-Norm
Function	                            File	                                Purpose
rms_norm_block_kernel               csrc/rmsnrom_kernel.cu
rms_norm_block_cuda                 csrc/rmsnrom_kernel.cu
rms_norm_warp_kernel                csrc/rmsnrom_kernel.cu
rms_norm_warp_cuda                  csrc/rmsnrom_kernel.cu
rms_norm_warp_vector_kernel         csrc/rmsnorm_kernel.cu
rms_norm_warp                       csrc/rmsnrom.cpp
rms_norm_block                      csrc/rmsnrom.cpp