from __future__ import annotations

from datetime import datetime
from datetime import timezone
from pathlib import Path
from typing import Any

import torch
from benchmarks.benchmark_utils import benchmark_cuda_callable, collect_environment_metadata, effective_bandwidth_gbps,save_json
from llm_kernel_lab.validation import assert_tensors_close, tensor_error_metrics
from llm_kernel_lab import vector_add

SIZES = [17, 1024, 65536, 1048576, 16777216]

def iterations_for_size(num_elements: int)->int:
    if num_elements <= 4096:
        return 1000

    if num_elements <= 65_536:
        return 500

    if num_elements <= 1_048_576:
        return 100

    return 20

def main()->None:
    if not torch.cuda.is_available():
        raise RuntimeError( "CUDA is required")

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    metadata = collect_environment_metadata()

    print("Environment")
    print("-----------")
    print("PyTorch:", metadata["pytorch_version"])
    print( "PyTorch CUDA:", metadata["pytorch_cuda_version"])
    print("GPU:", metadata["device_name"])
    print( "Compute capability:",metadata["compute_capability"],)
    print()
    print(
        f"{'Elements':>12} "
        f"{'Implementation':>18} "
        f"{'Median (us)':>14} "
        f"{'P90 (us)':>12} "
        f"{'GB/s':>12} "
        f"{'CV (%)':>10}"
    )
    print("-" * 84)

    case_results: list[dict[str, Any]] = []

    for case_index, num_elements in enumerate(SIZES):
        input_a = torch.randn(num_elements,device="cuda",dtype=torch.float32,)
        input_b = torch.randn(num_elements,device="cuda",dtype=torch.float32,)
        expected = torch.add(input_a,input_b,)
        actual = vector_add(input_a,input_b,)
        assert_tensors_close(actual, expected,)

        error_metrics = tensor_error_metrics(actual,expected,)
        iterations_per_sample = iterations_for_size(num_elements)

        implementations = [("torch.add", lambda:torch.add(input_a, input_b)),("cuda_extension", lambda: vector_add(input_a, input_b))]

        #reduce systematic ordering bias
        if case_index % 2 == 1:
            implementations.reverse()

        implementation_result: dict[str, dict[str,Any]] = {}
        bytes_moved = 3 * num_elements * input_a.element_size()     #俩输入，一个输出

        for name, function in implementations :
            timing = benchmark_cuda_callable(function, warmup_iterations=20,samples=30,iterations_per_sample=iterations_per_sample)
            bandwidth = effective_bandwidth_gbps(bytes_moved, timing.median_ms)
            implementation_result[name] = {
                "timing": timing.to_dict(),
                "effective_bandwidth_gbps":bandwidth,
            }
            print(
                f"{num_elements:>12d} "
                f"{name:>18} "
                f"{timing.median_ms * 1000:>14.3f} "
                f"{timing.p90_ms * 1000:>12.3f} "
                f"{bandwidth:>12.3f} "
                f"{timing.coefficient_of_variation * 100:>10.2f}"
            )
        torch_median = implementation_result["torch.add"]["timing"]["median_ms"]
        extension_median = implementation_result["cuda_extension"]["timing"]["median_ms"]

        speedup_over_torch = torch_median / extension_median        #自定义cuda扩展相对于pytorch内置实现的加速比

        case_results.append(
             {
                "num_elements": num_elements,
                "shape": [num_elements],
                "dtype": str(input_a.dtype),
                "bytes_moved": bytes_moved,
                "iterations_per_sample": (iterations_per_sample),
                "correctness": {
                    "max_absolute_error": (error_metrics.max_absolute_error),
                    "mean_absolute_error": ( error_metrics.mean_absolute_error ),
                    "max_relative_error": (error_metrics.max_relative_error),
                },
                "implementations": (implementation_result),
                "cuda_extension_speedup_over_torch": (speedup_over_torch),
            }
        )
        del actual
        del expected
        del input_a
        del input_b

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    output_path = Path("benchmarks/results/raw") / f"vector_add_{timestamp}.json"
    save_json(
        {
            "benchmark": "vector_add",
            "metadata": metadata,
            "cases": case_results,
        },
        output_path,
    )

    print()
    print("Raw result:", output_path)


if __name__ == "__main__":
    main()

