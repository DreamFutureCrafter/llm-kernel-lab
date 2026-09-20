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

### Available operators

## Vector Add

```python
import torch
from llm_kernel_lab import vector_add

input_a = torch.randn(1024, device="cuda", dtype=torch.float32)
input_b = torch.randn_like(input_a)

output = vector_add(input_a, input_b)
```

The current Vector Add implementation supports contiguous CUDA
tensors with the `torch.float32` dtype.

## Row-wise Softmax baseline
```bash
import torch

from llm_kernel_lab import rowwise_softmax

input_tensor = torch.randn(
    32,
    1024,
    device="cuda",
    dtype=torch.float32,
)

output = rowwise_softmax(
    input_tensor
)
```
The baseline assigns one CUDA thread to each row.

## Block-per-row Softmax
```bash
import torch

from llm_kernel_lab import rowwise_softmax_block

input_tensor = torch.randn(
    32,
    1024,
    device="cuda",
    dtype=torch.float32,
)

output = rowwise_softmax_block(
    input_tensor
)
```
The block-per-row implementation:
- assigns one CUDA block to each row
- assigns adjacent columns to adjacent threads
- uses Shared Memory for maximum reduction
- uses Shared Memory for sum reduction
- supports non-power-of-two column counts
- uses maximum subtraction for numerical stability
Both implementations currently require:
- a CUDA tensor
- the torch.float32 dtype
- contiguous memory
- at least one tensor dimension

## Correctness tests
```bash
python -m pytest -q
```
The tests cover:
- one-dimensional and multidimensional inputs
- power-of-two and non-power-of-two column counts
- empty tensors
- numerical stability
- probability properties
- custom CUDA streams
- invalid devices
- invalid dtypes
- noncontiguous tensors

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

Row-wise Softmax
```bash
python -m benchmarks.bench_softmax
```
The Softmax benchmark compares:
- torch.softmax
- one-thread-per-row CUDA baseline
- block-per-row CUDA implementation
It reports:
- median latency
- P90 latency
- coefficient of variation
- rows per second
- speedup over PyTorch
- speedup over the CUDA baseline
- correctness metrics
- environment metadata
Raw benchmark results are written to:
```text
benchmarks/results/raw/
```

Raw results are excluded from Git.

## Current status
- PyTorch Softmax and RMSNorm references
- Python-callable CUDA extension
- unified C++ binding entry point
- CUDA FP32 Vector Add
- numerically stable CUDA Softmax baseline
- block-per-row CUDA Softmax
- Shared Memory max and sum reductions
- reusable correctness validation
- reusable CUDA Event benchmark framework
- environment and raw-result metadata