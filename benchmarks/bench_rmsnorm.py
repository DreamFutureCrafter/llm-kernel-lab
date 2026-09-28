from __future__ import annotations

from datetime import datetime
from datetime import timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as functional

from benchmarks.benchmark_utils import benchmark_cuda_callable,collect_environment_metadata,save_json
from llm_kernel_lab import rms_norm_block,rms_norm_warp
from llm_kernel_lab.validation import assert_tensors_close


SHAPES = [
    (1, 17),
    (32, 128),
    (512, 257),
    (4096, 32),
    (4096, 128),
    (4096, 1024),
    (128, 4096),
]


def iterations_for_shape(shape: tuple[int, int],) -> int:
    elements = shape[0] * shape[1]
    if elements <= 4096:
        return 100
    if elements <= 131072:
        return 20
    return 5

def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError( "CUDA is required")
    torch.manual_seed(42)

    metadata = collect_environment_metadata()

    print("GPU:",metadata["device_name"],)
    print("PyTorch:",metadata["pytorch_version"],)
    print()
    print(
        f"{'Shape':>12} "
        f"{'Implementation':>18} "
        f"{'Median (us)':>14} "
        f"{'P90 (us)':>12} "
        f"{'CV (%)':>10} "
        f"{'vs Torch':>10} "
        f"{'Warp/Block':>12}"
    )

    print("-" * 108)

    cases: list[dict[str, Any]] = []

    for shape in SHAPES:
        rows, hidden_size = shape

        input_tensor = torch.randn(shape,device="cuda",dtype=torch.float32,)
        weight = torch.randn(hidden_size,device="cuda",dtype=torch.float32,)

        functions = {
            "torch.rms_norm": (lambda: functional.rms_norm(
                input_tensor,
                normalized_shape=(hidden_size,),
                weight=weight,
                eps=1e-6,
            )),
            "cuda_block":     (lambda: rms_norm_block(input_tensor,weight)),
            "cuda_warp":      (lambda: rms_norm_warp(input_tensor,weight)),
        }

        expected = functions["torch.rms_norm"]()

        for name in ["cuda_block","cuda_warp"]:
            assert_tensors_close(
                functions[name](),
                expected,
                rtol=1e-5,
                atol=1e-6,
            )

        iterations = iterations_for_shape(shape)

        timings = {
            name: benchmark_cuda_callable(
                function,
                warmup_iterations=20,
                samples=30,
                iterations_per_sample=iterations,
            )
            for name, function in functions.items()
        }

        torch_ms = timings["torch.rms_norm"].median_ms
        block_ms = timings["cuda_block"].median_ms
        warp_ms  = timings["cuda_warp"].median_ms
        warp_over_block = ( block_ms / warp_ms )
        shape_text = ( f"{rows}x{hidden_size}" )

        for name in ["torch.rms_norm","cuda_block","cuda_warp"]:
            timing = timings[name]
            relative_to_torch = ( torch_ms / timing.median_ms )
            comparison = (
                f"{warp_over_block:.3f}"
                if name == "cuda_warp"
                else "-"
            )
            print(
                f"{shape_text:>12} "
                f"{name:>18} "
                f"{timing.median_ms * 1000:>14.3f} "
                f"{timing.p90_ms * 1000:>12.3f} "
                f"{timing.coefficient_of_variation * 100:>10.2f} "
                f"{relative_to_torch:>10.3f} "
                f"{comparison:>12}"
            )

        print("-" * 108)

        cases.append(
            {
                "shape": list(shape),
                "iterations_per_sample": (iterations),
                "implementations": {
                    name: timing.to_dict()
                    for name, timing in timings.items()
                },
                "warp_speedup_over_block": (warp_over_block),
            }
        )

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    output_path = (
        Path("benchmarks/results/raw")
        / f"rmsnorm_block_warp_{timestamp}.json"
    )

    save_json(
        {
            "benchmark": ("rmsnorm_fp32_block_warp"),
            "metadata": metadata,
            "cases": cases,
        },
        output_path,
    )

    print("Warp/Block = Block latency / Warp latency.")
    print("Above 1.0 means Warp is faster.")
    print("Raw result:",output_path,)


if __name__ == "__main__":
    main()