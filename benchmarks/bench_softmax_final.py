from __future__ import annotations

from datetime import datetime
from datetime import timezone
from pathlib import Path
from typing import Any

import torch

from benchmarks.benchmark_utils import benchmark_cuda_callable,collect_environment_metadata,effective_bandwidth_gbps,save_json
from llm_kernel_lab import rowwise_softmax_auto,rowwise_softmax_block,rowwise_softmax_triton,rowwise_softmax_warp
from llm_kernel_lab import stable_softmax_reference
from llm_kernel_lab.validation import  assert_tensors_close, tensor_error_metrics



SHAPES = [
    (1, 17),
    (1, 1024),
    (32, 128),
    (32, 512),
    (32, 768),
    (32, 1024),
    (512, 128),
    (512, 512),
    (512, 768),
    (512, 1024),
    (4096, 32),
    (4096, 257),
    (4096, 512),
    (4096, 640),
    (4096, 768),
    (4096, 896),
    (4096, 1024),
    (128, 4096),
]


IMPLEMENTATION_ORDER = [
    "torch.softmax",
    "cuda_block",
    "cuda_warp",
    "cuda_auto",
    "triton",
]


def iterations_for_shape(shape: tuple[int, int],) -> int:
    num_elements = shape[0] * shape[1]
    if num_elements <= 4_096:
        return 500
    if num_elements <= 65_536:
        return 100
    if num_elements <= 1_048_576:
        return 20
    return 5

def error_metrics_to_dict(actual: torch.Tensor,expected: torch.Tensor,) -> dict[str, float]:
    metrics = tensor_error_metrics(actual,expected,)
    return {
        "max_absolute_error": ( metrics.max_absolute_error ),
        "mean_absolute_error": (metrics.mean_absolute_error),
        "max_relative_error": (metrics.max_relative_error),
    }

def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError( "CUDA is required")
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    metadata = collect_environment_metadata()

    print("Environment")
    print("-----------")
    print("PyTorch:",metadata["pytorch_version"],)
    print("PyTorch CUDA:",metadata["pytorch_cuda_version"],)
    print("GPU:",metadata["device_name"],)
    print("Compute capability:",metadata["compute_capability"])
    print()
    print(
        f"{'Shape':>14} "
        f"{'Implementation':>18} "
        f"{'Median (us)':>14} "
        f"{'P90 (us)':>12} "
        f"{'GB/s':>10} "
        f"{'CV (%)':>10} "
        f"{'vs Torch':>10}"
    )

    print("-" * 108)

    case_results: list[dict[str, Any]] = []

    for case_index, shape in enumerate(SHAPES):
        input_tensor = torch.randn(shape,device="cuda",dtype=torch.float32)

        expected = stable_softmax_reference(input_tensor)

        functions = {
            "torch.softmax": (lambda: torch.softmax(input_tensor,dim=-1)),
            "cuda_block":    (lambda: rowwise_softmax_block(input_tensor)),
            "cuda_warp":     (lambda: rowwise_softmax_warp(input_tensor)),
            "cuda_auto":     (lambda: rowwise_softmax_auto(input_tensor)),
            "triton":        (lambda: rowwise_softmax_triton(input_tensor)),
        }

        correctness_outputs = {
            name: functions[name]()
            for name in ["cuda_block","cuda_warp","cuda_auto","triton"]
        }

        for output in correctness_outputs.values():
            assert_tensors_close(
                output,
                expected,
                rtol=1e-5,
                atol=1e-6,
            )

        correctness = {
            name: error_metrics_to_dict(output,expected)
            for name, output in correctness_outputs.items()
        }

        iterations_per_sample = (iterations_for_shape(shape))

        rotated_names = (
            IMPLEMENTATION_ORDER[case_index % len(IMPLEMENTATION_ORDER):]
            + IMPLEMENTATION_ORDER[:case_index % len(IMPLEMENTATION_ORDER)]
        )

        implementation_results: dict[str, dict[str, Any]] = {}

        bytes_moved = (2 * input_tensor.numel() * input_tensor.element_size())

        for name in rotated_names:
            timing = benchmark_cuda_callable(
                functions[name],
                warmup_iterations=20,
                samples=30,
                iterations_per_sample=(iterations_per_sample),
            )
            bandwidth = effective_bandwidth_gbps(bytes_moved,timing.median_ms,)
            implementation_results[name] = {
                "timing": timing.to_dict(),
                "effective_bandwidth_gbps": (bandwidth),
            }

        torch_median_ms = implementation_results["torch.softmax"]["timing"]["median_ms"]

        for name in IMPLEMENTATION_ORDER:
            result = implementation_results[name]
            timing = result["timing"]
            speedup_vs_torch = ( torch_median_ms / timing["median_ms"] )
            shape_text = "x".join(str(dimension) for dimension in shape)
            print(
                f"{shape_text:>14} "
                f"{name:>18} "
                f"{timing['median_ms'] * 1000:>14.3f} "
                f"{timing['p90_ms'] * 1000:>12.3f} "
                f"{result['effective_bandwidth_gbps']:>10.3f} "
                f"{timing['coefficient_of_variation'] * 100:>10.2f} "
                f"{speedup_vs_torch:>10.3f}"
            )

        block_median_ms = implementation_results["cuda_block"]["timing"]["median_ms"]
        warp_median_ms = implementation_results["cuda_warp"]["timing"]["median_ms"]
        auto_median_ms = implementation_results["cuda_auto"]["timing"]["median_ms"]

        if warp_median_ms < block_median_ms:
            best_direct_cuda = "cuda_warp"
            best_direct_cuda_ms = (warp_median_ms)
        else:
            best_direct_cuda = "cuda_block"
            best_direct_cuda_ms = (block_median_ms)

        auto_efficiency = ( best_direct_cuda_ms / auto_median_ms )

        print(
            f"{'':>14} "
            f"{'Dispatch check':>18} "
            f"best={best_direct_cuda}, "
            f"auto/best={auto_efficiency:.3f}"
        )

        print("-" * 108)

        case_results.append(
            {
                "shape": list(shape),
                "num_rows": (input_tensor.numel() // input_tensor.size(-1)),
                "num_columns": (input_tensor.size(-1)),
                "num_elements": (input_tensor.numel()),
                "dtype": str(input_tensor.dtype),
                "iterations_per_sample": (iterations_per_sample),
                "correctness": correctness,
                "implementations": (implementation_results),
                "best_direct_cuda": (best_direct_cuda),
                "auto_efficiency_vs_best_direct_cuda": (auto_efficiency),
            }
        )

        del correctness_outputs
        del expected
        del input_tensor

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    output_path = (
        Path("benchmarks/results/raw")
        / f"softmax_final_{timestamp}.json"
    )

    save_json(
        {
            "benchmark": ("rowwise_softmax_final_comparison"),
            "metadata": metadata,
            "cases": case_results,
        },
        output_path,
    )

    print()
    print("vs Torch = torch latency / implementation latency.")
    print("A value above 1.0 means the implementation is faster.")
    print("auto/best = fastest direct CUDA latency / auto latency.")
    print("A value close to 1.0 means dispatch selected the correct kernel.")
    print()
    print("Raw result:",output_path,)


if __name__ == "__main__":
    main()