#!/usr/bin/env bash

set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

export CUDA_HOME=/usr/local/cuda-13.2
export PATH="${CUDA_HOME}/bin:${PATH}"
export TORCH_CUDA_ARCH_LIST=8.9

# 默认只允许一个编译任务，降低 CPU 和内存峰值。
export MAX_JOBS="${MAX_JOBS:-1}"

# 限制相关 CPU 库的线程数；真正控制 Ninja 并发的是 MAX_JOBS。
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

LOG_DIRECTORY="${PROJECT_ROOT}/benchmarks/results/profiles"
mkdir -p "${LOG_DIRECTORY}"

BUILD_TIMESTAMP="$(date -u +%Y%m%dT%H%M%SZ)"
BUILD_LOG="${LOG_DIRECTORY}/build_${BUILD_TIMESTAMP}.log"

{
    echo "Project: ${PROJECT_ROOT}"
    echo "Python: $(command -v python)"
    echo "CUDA_HOME=${CUDA_HOME}"
    echo "TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST}"
    echo "MAX_JOBS=${MAX_JOBS}"

    python --version
    "${CUDA_HOME}/bin/nvcc" --version

    python -m pip install -e . \
        --no-deps \
        --no-build-isolation \
        -v
} 2>&1 | tee "${BUILD_LOG}"

echo "Build completed."
echo "Build log: ${BUILD_LOG}"