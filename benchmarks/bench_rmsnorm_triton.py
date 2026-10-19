""" 
测试内容

单独rmsnorm
CUDA scalar
CUDA vectorized
Triton num_warps=2
Triton num_warps=4
Triton num_warps=8 

residual add + rmsnorm
未融合 scalar
未融合 vectorized
CUDA fused reread
CUDA fused cache
Triton fused num_warps=2
Triton fused num_warps=4
Triton fused num_warps=8

"""


from __future__ import annotations

import argparse
import random
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import torch
import triton

from benchmarks.benchmark_utils import benchmark_cuda_callable
from benchmarks.benchmark_utils import collect_environment_metadata
from benchmarks.benchmark_utils import save_json

from llm_kernel_lab import add_rms_norm_unfused
from llm_kernel_lab import fused_add_rms_norm
from llm_kernel_lab import fused_add_rms_norm_reference
from llm_kernel_lab import fused_add_rms_norm_triton
from llm_kernel_lab import rms_norm_reference
from llm_kernel_lab import rms_norm_triton
from llm_kernel_lab import rms_norm_warp

from llm_kernel_lab.validation import assert_tensors_close
from llm_kernel_lab.validation import tensor_error_metrics


DTYPES = {
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}

CASES = {
    "short": [(1, 128), (4096, 32), (4096, 128)],
    "medium": [(4096, 1024)],
    "irregular": [(17, 257), (9, 1025)],
    "long": [(128, 4096)],
    "large": [(4096, 4096)],
}

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--operator",
        choices=["rmsnorm", "fused"],
        required=True,
    )
    parser.add_argument("--dtype", choices=DTYPES, default="fp16")
    parser.add_argument("--case", choices=CASES, default="medium")
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--order-seed", type=int, default=42)
    parser.add_argument(
        "--num-warps",
        type=int,
        nargs="+",
        default=[2, 4, 8],
    )

    args = parser.parse_args()

    if args.samples <= 0:
        parser.error("samples must be positive")

    if any(value not in (1, 2, 4, 8) for value in args.num_warps):
        parser.error("num-warps must be chosen from 1, 2, 4, 8")

    if not torch.cuda.is_available():
        parser.error("CUDA required")

    if args.dtype == "bf16" and not torch.cuda.is_bf16_supported():
        parser.error("BF16 unavailable")

    num_warps_values = list(dict.fromkeys(args.num_warps))
    dtype = DTYPES[args.dtype]
    epsilon = 1e-6

    environment = collect_environment_metadata()
    environment["triton_version"] = triton.__version__

    print("Environment")
    print("-----------")
    print("PyTorch:", environment["pytorch_version"])
    print("Triton:", environment["triton_version"])
    print("GPU:", environment["device_name"])
    print("Operator:", args.operator)
    print("Dtype:", args.dtype)

    baseline_name = (
        "cuda_scalar"
        if args.operator == "rmsnorm"
        else "unfused_scalar"
    )

    print("Speedup baseline:", baseline_name)
    print()
    print(
        f"{'Shape':>12} "
        f"{'Implementation':>18} "
        f"{'Median(us)':>12} "
        f"{'P90(us)':>12} "
        f"{'CV(%)':>9} "
        f"{'Speedup':>9} "
        f"{'MaxAbs':>12}"
    )

    payload = {
        "environment": environment,
        "operator": args.operator,
        "dtype": args.dtype,
        "case": args.case,
        "epsilon": epsilon,
        "input_seed": 42,
        "order_seed": args.order_seed,
        "num_warps": num_warps_values,
        "baseline": baseline_name,
        "timing_method": "CUDA Events around repeated Python calls",
        "semantics": {
            "forward_only": True,
            "out_of_place": True,
            "round_residual_before_rmsnorm": True,
        },
        "cases": [],
    }

    with torch.inference_mode():
        for num_rows, hidden_size in CASES[args.case]:
            torch.manual_seed(42)

            input_tensor = torch.randn((num_rows, hidden_size)).to(device="cuda", dtype=dtype)
            residual = torch.randn((num_rows, hidden_size)).to(device="cuda", dtype=dtype)
            weight = torch.randn(hidden_size).to(device="cuda", dtype=dtype)

            if args.operator == "rmsnorm":
                expected_results = (rms_norm_reference(input_tensor,weight,epsilon,),)

                implementations = {
                    "cuda_scalar": partial(
                        rms_norm_warp,
                        input_tensor,
                        weight,
                        epsilon,
                        vectorized=False,
                    ),
                    "cuda_vec": partial(
                        rms_norm_warp,
                        input_tensor,
                        weight,
                        epsilon,
                        vectorized=True,
                    ),
                }

                for num_warps in num_warps_values:
                    implementations[f"triton_w{num_warps}"] = partial(
                        rms_norm_triton,
                        input_tensor,
                        weight,
                        epsilon,
                        num_warps=num_warps,
                    )
            else:
                expected_results = fused_add_rms_norm_reference(
                    input_tensor,
                    residual,
                    weight,
                    epsilon,
                )

                implementations = {
                    "unfused_scalar": partial(
                        add_rms_norm_unfused,
                        input_tensor,
                        residual,
                        weight,
                        epsilon,
                        vectorized=False,
                    ),
                    "unfused_vec": partial(
                        add_rms_norm_unfused,
                        input_tensor,
                        residual,
                        weight,
                        epsilon,
                        vectorized=True,
                    ),
                    "cuda_reread": partial(
                        fused_add_rms_norm,
                        input_tensor,
                        residual,
                        weight,
                        epsilon,
                        cache_values=False,
                    ),
                    "cuda_cache": partial(
                        fused_add_rms_norm,
                        input_tensor,
                        residual,
                        weight,
                        epsilon,
                        cache_values=True,
                    ),
                }

                for num_warps in num_warps_values:
                    implementations[f"triton_w{num_warps}"] = partial(
                        fused_add_rms_norm_triton,
                        input_tensor,
                        residual,
                        weight,
                        epsilon,
                        num_warps=num_warps,
                    )

            implementation_names = list(implementations)

            random.Random(args.order_seed).shuffle(implementation_names)

            iterations_per_sample = (100 if input_tensor.numel() <= 131072 else 20)

            case_result = {
                "shape": [num_rows, hidden_size],
                "cuda_cache_eligible": hidden_size <= 1024,
                "execution_order": implementation_names,
                "warmup_iterations": 30,
                "samples": args.samples,
                "iterations_per_sample": iterations_per_sample,
                "results": {},
            }

            for implementation_name in implementation_names:
                implementation = implementations[implementation_name]

                actual = implementation()

                actual_results = (
                    (actual,)
                    if isinstance(actual, torch.Tensor)
                    else actual
                )

                assert_tensors_close(
                    actual_results[0],
                    expected_results[0],
                )

                if args.operator == "fused":
                    assert_tensors_close(
                        actual_results[1],
                        expected_results[1],
                        rtol=0.0,
                        atol=0.0,
                    )

                error = tensor_error_metrics(
                    actual_results[0],
                    expected_results[0],
                )

                del actual_results, actual

                def run_for_timing(function=implementation):
                    result = function()

                    # 融合实现仍然完整计算两个输出。
                    # 返回第一个输出只是适配公共计时工具。
                    if isinstance(result, tuple):
                        return result[0]

                    return result

                timing = benchmark_cuda_callable(
                    run_for_timing,
                    warmup_iterations=30,
                    samples=args.samples,
                    iterations_per_sample=iterations_per_sample,
                )

                case_result["results"][implementation_name] = {
                    "timing": timing.to_dict(),
                    "max_absolute_error": error.max_absolute_error,
                    "mean_absolute_error": error.mean_absolute_error,
                }

            baseline_ms = case_result["results"][baseline_name][
                "timing"
            ]["median_ms"]

            for implementation_name in implementations:
                result = case_result["results"][implementation_name]
                timing = result["timing"]

                speedup = baseline_ms / timing["median_ms"]
                result["speedup_vs_baseline"] = speedup

                shape_text = f"{num_rows}x{hidden_size}"

                print(
                    f"{shape_text:>12} "
                    f"{implementation_name:>18} "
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
        / (
            f"day11_{args.operator}_{args.dtype}_"
            f"{args.case}_{timestamp}.json"
        )
    )

    save_json(payload, output_path)

    print()
    print("Raw result:", output_path)


if __name__ == "__main__":
    main()