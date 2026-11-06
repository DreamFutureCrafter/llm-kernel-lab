from __future__ import annotations

import argparse
import random
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import torch

from benchmarks.benchmark_utils import benchmark_cuda_callable
from benchmarks.benchmark_utils import collect_environment_metadata
from benchmarks.benchmark_utils import save_json

from llm_kernel_lab import build_rope_cache
from llm_kernel_lab import rope
from llm_kernel_lab import rope_reference

from llm_kernel_lab.validation import assert_tensors_close
from llm_kernel_lab.validation import tensor_error_metrics


CASES = {
    "decode": [
        (1, 1, 32, 128),
        (8, 1, 32, 128),
    ],
    "prefill": [
        (1, 128, 32, 128),
        (4, 512, 32, 128),
    ],
    "irregular": [
        (2, 7, 3, 10),
        (2, 17, 5, 96),
    ],
}

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--case",
        choices=CASES,
        default="prefill",
    )
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--order-seed", type=int, default=42)
    parser.add_argument("--start-pos", type=int, default=37)
    parser.add_argument("--theta", type=float, default=500000.0)

    args = parser.parse_args()

    if args.samples <= 0:
        parser.error("samples must be positive")

    if args.start_pos < 0:
        parser.error("start-pos must be nonnegative")

    if not torch.cuda.is_available():
        parser.error("CUDA required")

    environment = collect_environment_metadata()

    print("Environment")
    print("-----------")
    print("PyTorch:", environment["pytorch_version"])
    print("GPU:", environment["device_name"])
    print("Dtype: fp32")
    print("Layout: [B, S, H, D], adjacent pairs")
    print("start_pos:", args.start_pos)
    print("theta:", args.theta)
    print("Cache generation is excluded from timing.")
    print()

    print(
        f"{'Shape':>18} "
        f"{'Implementation':>17} "
        f"{'Median(us)':>12} "
        f"{'P90(us)':>12} "
        f"{'CV(%)':>9} "
        f"{'Speedup':>9} "
        f"{'MaxAbs':>12}"
    )

    payload = {
        "environment": environment,
        "dtype": "fp32",
        "layout": "BSHD",
        "pairing": "adjacent",
        "case": args.case,
        "theta": args.theta,
        "start_pos": args.start_pos,
        "input_seed": 42,
        "order_seed": args.order_seed,
        "cache_generation_in_timing": False,
        "baseline": "torch_reference",
        "timing_method": "CUDA Events around repeated Python calls",
        "cases": [],
    }

    with torch.inference_mode():
        for shape in CASES[args.case]:
            torch.manual_seed(42)

            input_tensor = torch.randn(shape).to("cuda")

            cos_cache, sin_cache = build_rope_cache(
                args.start_pos + shape[1],
                shape[-1],
                theta=args.theta,
            )

            implementations = {
                "torch_reference": partial(
                    rope_reference,
                    input_tensor,
                    cos_cache,
                    sin_cache,
                    args.start_pos,
                ),
                "cuda_baseline": partial(
                    rope,
                    input_tensor,
                    cos_cache,
                    sin_cache,
                    args.start_pos,
                ),
            }

            expected = implementations["torch_reference"]()

            execution_order = list(implementations)

            random.Random(args.order_seed).shuffle(
                execution_order
            )

            iterations_per_sample = (
                100 if input_tensor.numel() <= 131072 else 20
            )

            case_result = {
                "shape": list(shape),
                "execution_order": execution_order,
                "warmup_iterations": 30,
                "samples": args.samples,
                "iterations_per_sample": iterations_per_sample,
                "results": {},
            }

            for implementation_name in execution_order:
                implementation = implementations[implementation_name]

                actual = implementation()

                assert_tensors_close(actual, expected)

                error = tensor_error_metrics(actual, expected)
                del actual

                timing = benchmark_cuda_callable(
                    implementation,
                    warmup_iterations=30,
                    samples=args.samples,
                    iterations_per_sample=iterations_per_sample,
                )

                case_result["results"][implementation_name] = {
                    "timing": timing.to_dict(),
                    "max_absolute_error": error.max_absolute_error,
                    "mean_absolute_error": error.mean_absolute_error,
                }

            baseline_ms = case_result["results"][
                "torch_reference"
            ]["timing"]["median_ms"]

            shape_text = "x".join(str(value) for value in shape)

            for implementation_name in implementations:
                result = case_result["results"][implementation_name]
                timing = result["timing"]

                speedup = baseline_ms / timing["median_ms"]
                result["speedup_vs_reference"] = speedup

                print(
                    f"{shape_text:>18} "
                    f"{implementation_name:>17} "
                    f"{timing['median_ms'] * 1000:>12.3f} "
                    f"{timing['p90_ms'] * 1000:>12.3f} "
                    f"{timing['coefficient_of_variation'] * 100:>9.2f} "
                    f"{speedup:>9.3f} "
                    f"{result['max_absolute_error']:>12.3e}"
                )

            payload["cases"].append(case_result)

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    output_path = (
        PROJECT_ROOT
        / "benchmarks"
        / "results"
        / "raw"
        / f"day12_rope_fp32_{args.case}_{timestamp}.json"
    )

    save_json(payload, output_path)

    print()
    print("Raw result:", output_path)


if __name__ == "__main__":
    main()