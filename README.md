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
- CUDA Toolkit 13.2
- PyTorch 2.12.1 with CUDA 13.2
- Python 3.11

## Setup and build

```bash
conda activate kernel-lab
bash scripts/build_extension.sh
```

## Build CUDA extension

The extension must be built inside the kernel-lab environment.

```bash
conda activate kernel-lab

TORCH_CUDA_ARCH_LIST=8.9 \
python -m pip install -e . \
  --no-deps \
  --no-build-isolation
```

## Available operators

### Vector Add

```python
import torch
from llm_kernel_lab import vector_add

input_a = torch.randn(1024, device="cuda", dtype=torch.float32)
input_b = torch.randn_like(input_a)

output = vector_add(input_a, input_b)
```

The current Vector Add implementation supports contiguous CUDA
tensors with the `torch.float32` dtype.

## Benchmark

Run the Vector Add benchmark from the project root:

```bash
python -m benchmarks.bench_vector_add
```

The benchmark performs:

- correctness validation before timing
- CUDA warmup
- repeated CUDA Event measurements
- median and P90 reporting
- effective-bandwidth calculation
- environment metadata collection
- raw JSON result export

Raw benchmark results are written to:

```text
benchmarks/results/raw/
```

Raw results are excluded from Git.

## Current status

- PyTorch reference implementations
- Python-callable CUDA extension
- CUDA FP32 Vector Add
- Unified correctness validation
- Reusable CUDA Event benchmark framework
- Environment and raw-result metadata