#!/usr/bin/env bash

set -euo pipefail

export CUDA_HOME=/usr/local/cuda-13.2
export PATH="${CUDA_HOME}/bin:${PATH}"
export TORCH_CUDA_ARCH_LIST=8.9

echo "CUDA_HOME=${CUDA_HOME}"
"${CUDA_HOME}/bin/nvcc" --version

python -m pip install -e . \
  --no-deps \
  --no-build-isolation \
  -v