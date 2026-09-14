# LLM Inference Kernel Lab

CUDA and Triton implementations of selected LLM inference
operators, with PyTorch references, correctness tests,
reproducible benchmarks and profiling reports.

## Planned operators

- Stable Softmax
- Fused Residual + RMSNorm
- Fused RoPE + KV Cache Append
- Decode Attention

## Implementations

Each major operator may contain:

- PyTorch reference
- CUDA baseline
- Optimized CUDA implementation
- Triton implementation
- Correctness tests
- Performance benchmarks
- Nsight Compute analysis

## Development environment

- Ubuntu 24.04 under WSL2
- NVIDIA RTX 4060 Laptop GPU
- CUDA Toolkit 13.3
- PyTorch 2.12.1 with CUDA 13.2
- Python 3.11

## Setup

```bash
conda activate kernel-lab
python -m pip install -e . --no-deps
```

## Build CUDA extension

The extension must be built inside the kernel-lab environment.

```bash
conda activate kernel-lab

TORCH_CUDA_ARCH_LIST=8.9 \
python -m pip install -e . \
  --no-deps \
  --no-build-isolation