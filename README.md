# LLM Inference Kernel Lab

面向大语言模型推理场景的 CUDA / Triton 算子实现与优化项目（个人学习项目）。

围绕 Softmax、RMSNorm、RoPE、连续 KV Cache 和单 token Decode Attention，
研究线程映射、低精度计算、向量化访存、算子融合、Online Softmax 与分段并行。

项目提供 PyTorch 参考实现、正确性与边界测试、CUDA Event 性能测量，
以及 Nsight Systems / Compute 分析，记录不同输入形状下的优化收益、
资源代价和适用范围。

## 已实现功能

| 模块 | 实现与优化 |
|---|---|
| Stable Softmax | CUDA 串行基线、Block/Warp 并行归约、自动选择、Triton 实现 |
| RMSNorm | Block/Warp 映射、低精度输入与 FP32 累积、向量化访存、Triton 对照 |
| Residual Add + RMSNorm | 融合计算，重新读取与缓存中间值两种策略 |
| RoPE | 基础实现、低精度支持、访存优化 |
| KV Cache Append | 连续 KV Cache 写入、边界检查、K 的 RoPE 与 KV 写入融合 |
| Decode Attention | 分阶段基线、分块 Online Softmax、split-KV 合并 |
| GQA Decode Attention | 直接读取紧凑 KV Cache，支持每请求不同的有效历史长度 |

Softmax 和 RMSNorm 系列包含 Triton 实现。
各模块的具体输入约束由 Python 接口、C++ 检查和测试共同定义。

## 代表性实验结果

以下结果来自 NVIDIA GeForce RTX 4060 Laptop GPU。
延迟加速比基于对应实验中同轮 CUDA Event 中位延迟计算。
不同输入、设备和运行条件下，需要重新测量。

| 实验 | 输入条件与对照 | 观察到的结果 |
|---|---|---|
| RoPE + KV Append 融合 | FP16，输入分别为 `[1,1,8,128]` 和 `[8,1,8,128]`，对比同轮较快的分步实现 | 中位延迟分别改善 2.14× 和 2.65× |
| 四段 Online Decode | FP16，B=1、H=8、L=2048、D=128，对比项目内三阶段基线 | 两种测试顺序下分别提速 2.35× 和 2.14× |
| 紧凑 GQA KV Cache | FP16，B=4、容量=2048、Hq=8、Hkv=2、D=128，对比展开到 8 个 KV 头的等价输入 | K+V 张量容量从 32 MiB 降至 8 MiB |
| GQA 访存 | 有效长度为 `[1,65,511,2048]`，4 个 split，NCU 采集 partial kernel | DRAM 读取量从 10.803 MB 降至 3.440 MB，L2 命中率从 1.60% 升至 70.39% |

实验中也记录了收益受限和性能退化的情况。

- RoPE 融合在 FP16 大 prefill 上，两种测量顺序出现不同的领先方向。
- GQA 混合长度场景的整算子延迟基本持平，主要观察到容量和访存收益。
- RMSNorm 缓存中间值减少了部分重复工作，同时增加寄存器需求，在已测的部分形状上慢于重新读取版本。
- Online Decode 的合适 split 数量受 batch size 和历史长度影响。

详细数据与分析见：

- [Residual Add + RMSNorm](docs/day10_fused_residual_rmsnorm.md)
- [CUDA 与 Triton RMSNorm 对照](docs/day11_triton_rmsnorm.md)
- [RoPE + KV Cache Append 融合](docs/day15_fused_rope_kv_cache.md)
- [Online Decode 与分段并行](docs/day17_decode_online.md)
- [GQA 与每请求变长 Decode](docs/day18_decode_gqa.md)

## 已验证环境

| 项目 | 版本或配置 |
|---|---|
| 操作系统 | Ubuntu 24.04，WSL2 |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU |
| Compute Capability | 8.9 |
| Python | 3.11 |
| PyTorch | 2.12.1+cu132 |
| Triton | 3.7.1 |
| CUDA Toolkit | 13.2 |

下列安装步骤以 Linux x86_64 / WSL2 和上述环境为基础。
首次安装流程需要可用的 NVIDIA 驱动、CUDA Toolkit 13.2、C++ 编译器及 Conda。

## 安装与构建

### 1. 获取项目并创建环境

```bash
git clone https://github.com/DreamFutureCrafter/llm-kernel-lab.git
cd llm-kernel-lab

conda create -n kernel-lab python=3.11 -y
conda activate kernel-lab
```

### 2. 安装 CUDA 版 PyTorch 和开发依赖

```bash
python -m pip install torch==2.12.1 \
    --index-url https://download.pytorch.org/whl/cu132
```

该版本 PyTorch 在 Linux 上声明依赖 `triton==3.7.1`。

```bash
python -m pip install -r requirements-dev.txt
```

检查安装结果：

```bash
python -c "import torch, triton; print('PyTorch:', torch.__version__); print('Triton:', triton.__version__); print('CUDA available:', torch.cuda.is_available())"
```

`CUDA available` 应为 `True`。

### 3. 构建 CUDA 扩展

```bash
MAX_JOBS=1 bash scripts/build_extension.sh
```

构建脚本默认使用：

- `CUDA_HOME=/usr/local/cuda-13.2`
- `TORCH_CUDA_ARCH_LIST=8.9`
- `MAX_JOBS=1`

可以通过环境变量指定 CUDA Toolkit 路径和目标 GPU 架构。
构建前应确认它们与本机硬件和 PyTorch 环境匹配。

构建过程使用当前 Python 环境中的 PyTorch，
通过 `--no-build-isolation` 编译扩展。
日志保存到 `benchmarks/results/profiles/`。

### 4. 检查扩展并运行测试

```bash
python -m scripts.check_extension
```

```bash
python -m pytest -q
```

测试内容包括参考实现对照、输入约束、不规则形状、
空 batch 或空 Tensor、自定义 CUDA stream 等。
具体覆盖范围以各模块测试文件为准。

## 使用示例

下面演示具有两种有效历史长度的 GQA Decode Attention。

```python
import torch

from llm_kernel_lab import (
    decode_attention_gqa,
    decode_attention_gqa_reference,
)

with torch.inference_mode():
    query_tensor = torch.randn(
        2, 1, 8, 128,
        device="cuda",
        dtype=torch.float16,
    )
    key_cache = torch.randn(
        2, 128, 2, 128,
        device="cuda",
        dtype=torch.float16,
    )
    value_cache = torch.randn_like(key_cache)

    valid_lengths = torch.tensor(
        [65, 128],
        dtype=torch.int64,
        device="cpu",
    )

    output_tensor = decode_attention_gqa(
        query_tensor,
        key_cache,
        value_cache,
        valid_lengths,
        num_splits=4,
    )

    reference_output = decode_attention_gqa_reference(
        query_tensor,
        key_cache,
        value_cache,
        valid_lengths,
    )

    print("Output shape:", tuple(output_tensor.shape))
    print(
        "Maximum absolute error:",
        (output_tensor.float() - reference_output.float()).abs().max().item(),
    )
```

输出形状为 `(2, 1, 8, 128)`。

## 性能测试

从项目根目录运行各模块 benchmark。

Softmax：

```bash
python -m benchmarks.bench_softmax_final
```

RoPE + KV Cache Append 融合：

```bash
python -m benchmarks.bench_fused_rope_kv_cache \
    --case decode8 --dtype fp16
```

Online Decode Attention：

```bash
python -m benchmarks.bench_decode_online \
    --case long --dtype fp16
```

GQA 与每请求变长 Decode Attention：

```bash
python -m benchmarks.bench_decode_gqa \
    --case gqa_mixed --dtype fp16 --num-splits 4
```

各 benchmark 提供正确性检查、预热和重复测量。
结果记录中位延迟、P90、CV，以及相应的环境和输入参数。

原始 JSON 保存到 `benchmarks/results/raw/`。
GQA 的 K/V 展开在计时区间外完成。

性能结论使用以下口径：

- CUDA Event benchmark 用于比较完整算子调用的延迟。
- Nsight Systems 用于观察 kernel 数量、执行时间和时间线间隙。
- Nsight Compute 用于分析选定 kernel 的资源使用、缓存命中和 DRAM 流量。
- NCU replay 的测量条件需要与普通 benchmark 分别记录。

## Profiling

`script` 入口位于 `scripts/`，包括：

- `profile_rmsnorm.py`
- `profile_rmsnorm_triton.py`
- `profile_fused_rmsnorm.py`
- `profile_rope.py`
- `profile_rope_optimized.py`
- `profile_kv_cache_append.py`
- `profile_fused_rope_kv_cache.py`
- `profile_decode_attention.py`
- `profile_decode_online.py`
- `profile_decode_gqa.py`

可以通过以下命令查看具体参数：

```bash
python -m scripts.profile_decode_gqa --help
```

各阶段采集方法和结果解释见 `docs/`。
原始 profiler 报告保存到 `benchmarks/results/profiles/`。

## 当前支持范围

- 面向 Forward 推理和算子级性能研究。
- Decode Attention 使用单 token query 和连续 KV Cache。
- GQA 要求 Query 头数为 KV 头数的整数倍。
- 当前 Online / GQA Decode Attention 的 head dimension 范围为 1～256。
- GQA 的 `valid_lengths` 为连续的 CPU int64 张量，每个有效长度至少为 1。
- CUDA Softmax 当前支持 FP32。
- 各模块分别定义 dtype、布局和形状限制，调用前可参考接口与测试。
- 已记录的性能结果来自 RTX 4060 Laptop GPU。

## 项目结构

```text
llm-kernel-lab/
├── llm_kernel_lab/       Python API、参考实现和 Triton kernel
├── csrc/                 C++ binding 与 CUDA kernel
├── tests/                正确性和边界测试
├── benchmarks/           CUDA Event benchmark
├── scripts/              构建、环境检查和 profiling 入口
└── docs/                 实验记录与性能分析
```

编译产物、Python 缓存、原始 benchmark JSON 和 profiler 报告由 `.gitignore` 排除。

## 实验文档

- [Softmax 调度与 Triton](docs/day7_softmax_dispatch_triton.md)
- [RMSNorm 低精度与向量化](docs/day9_rmsnorm_precision_vectorization.md)
- [Residual Add + RMSNorm](docs/day10_fused_residual_rmsnorm.md)
- [Triton RMSNorm](docs/day11_triton_rmsnorm.md)
- [RoPE 优化](docs/day13_rope_optimization.md)
- [KV Cache Append](docs/day14_kv_cache_append.md)
- [RoPE + KV Cache Append 融合](docs/day15_fused_rope_kv_cache.md)
- [Decode Attention 基线](docs/day16_decode_attention_baseline.md)
- [Online Decode Attention](docs/day17_decode_online.md)
- [GQA 与变长 Decode](docs/day18_decode_gqa.md)
