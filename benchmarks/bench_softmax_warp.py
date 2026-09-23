from __future__ import annotations

from datetime import datetime
from datetime import timezone
from pathlib import Path
from typing import Any

import torch

from benchmarks.benchmark_utils import (
    benchmark_cuda_callable,
    collect_environment_metadata,
    save_json,
)
from llm_kernel_lab import rowwise_softmax_block
from llm_kernel_lab import rowwise_softmax_warp
from llm_kernel_lab import stable_softmax_reference
from llm_kernel_lab.validation import (
    assert_tensors_close,
    tensor_error_metrics,
)


SHAPES = [
    (1, 17),
    (1, 32),
    (1, 64),
    (1, 128),
    (1, 256),
    (1, 257),
    (1, 512),
    (1, 1024),
    (1, 4096),
    (4096, 17),
    (4096, 32),
    (4096, 64),
    (4096, 128),
    (4096, 256),
    (4096, 257),
    (4096, 512),
    (4096, 1024),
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


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    metadata = collect_environment_metadata()

    print("Environment")
    print("-----------")
    print("PyTorch:",metadata["pytorch_version"],)
    print("PyTorch CUDA:",metadata["pytorch_cuda_version"],)
    print("GPU:",metadata["device_name"],)
    print("Compute capability:",metadata["compute_capability"],)
    print()

    print(
        f"{'Shape':>16} "
        f"{'Implementation':>18} "
        f"{'Median (us)':>14} "
        f"{'P90 (us)':>12} "
        f"{'Rows/s':>14} "
        f"{'CV (%)':>10} "
        f"{'vs Torch':>10} "
        f"{'Warp/Block':>12}"
    )

    print("-" * 120)

    case_results: list[dict[str, Any]] = []

    for case_index, shape in enumerate(SHAPES):
        input_tensor = torch.randn(shape,device="cuda",dtype=torch.float32,)
        expected = stable_softmax_reference(input_tensor)
        block_output = rowwise_softmax_block(input_tensor)
        warp_output = rowwise_softmax_warp(input_tensor)

        assert_tensors_close(block_output,expected,rtol=1e-5,atol=1e-6,)
        assert_tensors_close(warp_output,expected,rtol=1e-5,atol=1e-6,)

        block_error = tensor_error_metrics(block_output,expected,)

        warp_error = tensor_error_metrics(warp_output,expected,)
        num_rows = (input_tensor.numel()// input_tensor.size(-1))

        num_columns = input_tensor.size(-1)
        num_elements = input_tensor.numel()

        iterations_per_sample = (iterations_for_shape(shape))

        implementations = [
            (
                "torch.softmax",
                lambda: torch.softmax(
                    input_tensor,
                    dim=-1,
                ),
            ),
            (
                "cuda_block",
                lambda: rowwise_softmax_block(
                    input_tensor
                ),
            ),
            (
                "cuda_warp",
                lambda: rowwise_softmax_warp(
                    input_tensor
                ),
            ),
        ]

        rotation = (case_index% len(implementations))

        implementations = (implementations[rotation:]+ implementations[:rotation])

        implementation_results: dict[str,dict[str, Any],] = {}

        for name, function in implementations:
            timing = benchmark_cuda_callable(
                function,
                warmup_iterations=20,
                samples=30,
                iterations_per_sample=(
                    iterations_per_sample
                ),
            )

            median_seconds = (timing.median_ms / 1000.0)

            rows_per_second = (num_rows / median_seconds)

            implementation_results[name] = {
                "timing": timing.to_dict(),
                "rows_per_second": (
                    rows_per_second
                ),
            }

        torch_median_ms = (
            implementation_results[
                "torch.softmax"
            ]["timing"]["median_ms"]
        )

        block_median_ms = (
            implementation_results[
                "cuda_block"
            ]["timing"]["median_ms"]
        )

        warp_median_ms = (
            implementation_results[
                "cuda_warp"
            ]["timing"]["median_ms"]
        )

        warp_speedup_over_block = (
            block_median_ms
            / warp_median_ms
        )

        shape_text = "x".join(
            str(dimension)
            for dimension in shape
        )

        for name in [
            "torch.softmax",
            "cuda_block",
            "cuda_warp",
        ]:
            result = implementation_results[name]
            timing = result["timing"]

            speedup_vs_torch = (
                torch_median_ms
                / timing["median_ms"]
            )

            if name == "cuda_warp":
                warp_over_block_text = (
                    f"{warp_speedup_over_block:.3f}"
                )
            elif name == "cuda_block":
                warp_over_block_text = "1.000"
            else:
                warp_over_block_text = "-"

            print(
                f"{shape_text:>16} "
                f"{name:>18} "
                f"{timing['median_ms'] * 1000:>14.3f} "
                f"{timing['p90_ms'] * 1000:>12.3f} "
                f"{result['rows_per_second']:>14.3f} "
                f"{timing['coefficient_of_variation'] * 100:>10.2f} "
                f"{speedup_vs_torch:>10.3f} "
                f"{warp_over_block_text:>12}"
            )

        case_results.append(
            {
                "shape": list(shape),
                "num_rows": num_rows,
                "num_columns": num_columns,
                "num_elements": num_elements,
                "dtype": str(input_tensor.dtype),
                "iterations_per_sample": (
                    iterations_per_sample
                ),
                "correctness": {
                    "cuda_block": {
                        "max_absolute_error": (
                            block_error.max_absolute_error
                        ),
                        "mean_absolute_error": (
                            block_error.mean_absolute_error
                        ),
                        "max_relative_error": (
                            block_error.max_relative_error
                        ),
                    },
                    "cuda_warp": {
                        "max_absolute_error": (
                            warp_error.max_absolute_error
                        ),
                        "mean_absolute_error": (
                            warp_error.mean_absolute_error
                        ),
                        "max_relative_error": (
                            warp_error.max_relative_error
                        ),
                    },
                },
                "implementations": (
                    implementation_results
                ),
                "cuda_warp_speedup_over_block": (
                    warp_speedup_over_block
                ),
                "cuda_warp_speedup_over_torch": (
                    torch_median_ms
                    / warp_median_ms
                ),
                "cuda_block_speedup_over_torch": (
                    torch_median_ms
                    / block_median_ms
                ),
            }
        )

        del block_output
        del warp_output
        del expected
        del input_tensor

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%SZ")

    output_path = (
        Path("benchmarks/results/raw")
        / f"softmax_warp_{timestamp}.json"
    )

    save_json(
        {
            "benchmark": (
                "rowwise_softmax_warp_crossover"
            ),
            "metadata": metadata,
            "cases": case_results,
        },
        output_path,
    )

    print()
    print(
        "Warp/Block = block latency / warp latency."
    )
    print(
        "A value above 1.0 means Warp is faster."
    )
    print(
        "A value below 1.0 means Block is faster."
    )
    print()
    print(
        "Raw result:",
        output_path,
    )


if __name__ == "__main__":
    main()