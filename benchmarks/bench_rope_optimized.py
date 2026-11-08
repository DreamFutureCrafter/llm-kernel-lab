from __future__ import annotations

import argparse
import random
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import torch

from benchmarks.benchmark_utils import benchmark_cuda_callable
from benchmarks.benchmark_utils import collect_environment_metadata, save_json
from llm_kernel_lab import build_rope_cache, rope, rope_optimized, rope_reference
from llm_kernel_lab.validation import assert_tensors_close, tensor_error_metrics


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DTYPES = {
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}

CASES = {
    "decode": [(1, 1, 32, 128), (8, 1, 32, 128)],
    "prefill": [(1, 128, 32, 128), (4, 512, 32, 128), (4, 512, 8, 128)],
    "irregular": [(2, 7, 3, 10), (2, 17, 5, 96)],
}


def reference_output(input_tensor, cos_cache, sin_cache, start_pos):
    return rope_reference(
        input_tensor.float(), cos_cache, sin_cache, start_pos
    ).to(input_tensor.dtype)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dtype", choices=DTYPES, default="fp16")
    parser.add_argument("--case", choices=CASES, default="prefill")
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--order-seed", type=int, default=42)
    args = parser.parse_args()

    if args.samples <= 0 or not torch.cuda.is_available():
        parser.error("positive samples and an available CUDA device are required")

    dtype = DTYPES[args.dtype]
    start_pos = 37
    theta = 500000.0
    payload = {
        "environment": collect_environment_metadata(),
        "dtype": args.dtype,
        "case": args.case,
        "layout": "BSHD",
        "pairing": "adjacent",
        "start_pos": start_pos,
        "theta": theta,
        "input_seed": 42,
        "order_seed": args.order_seed,
        "cache_generation_in_timing": False,
        "timing_method": "CUDA Events around repeated Python calls",
        "baseline": "cuda_scalar",
        "cases": [],
    }

    print("GPU:", payload["environment"]["device_name"])
    print("dtype:", args.dtype, "order_seed:", args.order_seed)
    print(
        f"{'Shape':>18} {'Implementation':>16} {'Median(us)':>11} "
        f"{'P90(us)':>11} {'CV(%)':>8} {'vsScalar':>9} {'MaxAbs':>11}"
    )

    with torch.inference_mode():
        for shape in CASES[args.case]:
            torch.manual_seed(42)
            input_tensor = torch.randn(shape).to(device="cuda", dtype=dtype)
            cos_cache, sin_cache = build_rope_cache(
                start_pos + shape[1], shape[-1], theta=theta
            )
            inputs = (input_tensor, cos_cache, sin_cache, start_pos)
            implementations = {
                "torch_reference": partial(reference_output, *inputs),
                "cuda_scalar": partial(rope_optimized, *inputs, vectorized=False),
                "cuda_vector": partial(rope_optimized, *inputs, vectorized=True),
            }
            if dtype == torch.float32:
                implementations["day12_baseline"] = partial(rope, *inputs)

            expected = implementations["torch_reference"]()
            execution_order = list(implementations)
            random.Random(args.order_seed).shuffle(execution_order)

            elements_per_pack = 16 // input_tensor.element_size()
            width_supports_pack = shape[-1] % elements_per_pack == 0
            iterations_per_sample = 100 if input_tensor.numel() <= 131072 else 20
            case_result = {
                "shape": list(shape),
                "execution_order": execution_order,
                "warmup_iterations": 30,
                "samples": args.samples,
                "iterations_per_sample": iterations_per_sample,
                "elements_per_thread_day13": (
                    elements_per_pack if width_supports_pack else 2
                ),
                "input_pointer_mod_16": input_tensor.data_ptr() % 16,
                "width_supports_pack": width_supports_pack,
                "results": {},
            }

            for name in execution_order:
                function = implementations[name]
                actual = function()
                assert_tensors_close(actual, expected)
                error = tensor_error_metrics(actual, expected)
                del actual

                timing = benchmark_cuda_callable(
                    function,
                    warmup_iterations=30,
                    samples=args.samples,
                    iterations_per_sample=iterations_per_sample,
                )
                case_result["results"][name] = {
                    "timing": timing.to_dict(),
                    "max_absolute_error": error.max_absolute_error,
                    "mean_absolute_error": error.mean_absolute_error,
                }

            scalar_ms = case_result["results"]["cuda_scalar"]["timing"]["median_ms"]
            shape_text = "x".join(map(str, shape))

            for name in implementations:
                result = case_result["results"][name]
                timing = result["timing"]
                speedup = scalar_ms / timing["median_ms"]
                result["speedup_vs_scalar"] = speedup
                print(
                    f"{shape_text:>18} {name:>16} "
                    f"{timing['median_ms'] * 1000:>11.3f} "
                    f"{timing['p90_ms'] * 1000:>11.3f} "
                    f"{timing['coefficient_of_variation'] * 100:>8.2f} "
                    f"{speedup:>9.3f} {result['max_absolute_error']:>11.3e}"
                )

            payload["cases"].append(case_result)
            del expected

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output_path = (
        PROJECT_ROOT / "benchmarks" / "results" / "raw"
        / f"day13_rope_{args.dtype}_{args.case}_{timestamp}.json"
    )
    save_json(payload, output_path)
    print("Raw result:", output_path)


if __name__ == "__main__":
    main()