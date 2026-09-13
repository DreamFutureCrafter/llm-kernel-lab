# LLM Inference Kernel Lab Plan

## Project goals

The project focuses on framework-facing LLM inference kernels.
It does not aim to replace cuBLAS or reproduce all of vLLM.

## Stage 1: Infrastructure and Softmax

| Day | Task |
|---|---|
| 1 | Repository, environment and PyTorch references |
| 2 | First PyTorch C++/CUDA extension |
| 3 | Shared correctness and benchmark framework |
| 4 | CUDA row-wise Softmax baseline |
| 5 | Shared-memory and warp-reduction Softmax |
| 6 | Triton Softmax and three-way comparison |
| 7 | Edge tests, report and milestone |

## Stage 2: RMSNorm and Fusion

| Day | Task |
|---|---|
| 8 | RMSNorm reference and CUDA baseline |
| 9 | Shared-memory RMSNorm |
| 10 | Warp-shuffle RMSNorm |
| 11 | FP16 input, FP32 accumulation and vectorization |
| 12 | Fused Residual and RMSNorm |
| 13 | Triton, benchmark and Nsight analysis |

## Stage 3: RoPE and KV Cache

| Day | Task |
|---|---|
| 14 | RoPE mathematics, layout and reference |
| 15 | CUDA RoPE FP32 |
| 16 | FP16, half2 and vectorized RoPE |
| 17 | Contiguous KV Cache and Python reference |
| 18 | CUDA KV Cache Append |
| 19 | Fused RoPE and KV Cache Append with GQA |

## Stage 4: Decode Attention

| Day | Task |
|---|---|
| 20 | Decode Attention mathematics and reference |
| 21 | CUDA Decode Attention baseline |
| 22 | Tiled K/V loading and Online Softmax |
| 23 | Variable lengths, GQA and edge handling |
| 24 | Nsight analysis and block-size tuning |
| 25 | API, README, performance report and release |

## Completion criteria

- Python-callable CUDA extensions
- PyTorch, CUDA and Triton comparisons
- FP32 and FP16 support
- Irregular-shape correctness tests
- Reproducible benchmarks
- Results on RTX 4060, RTX 4090 and RTX 5880
- Profiling-backed optimization conclusions
- Complete README and performance report
- GitHub release