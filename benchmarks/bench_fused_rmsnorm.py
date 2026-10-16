import argparse
import random

from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import torch

from benchmarks.benchmark_utils import benchmark_cuda_callable,collect_environment_metadata,save_json
from llm_kernel_lab import add_rms_norm_unfused,fused_add_rms_norm,fused_add_rms_norm_reference
from llm_kernel_lab.validation import  assert_tensors_close, tensor_error_metrics


DTYPES = {
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}

CASE_SHAPES = {
    "small": [(1, 128), (32, 128)],
    "medium": [(4096, 1024)],
    "irregular": [(17, 257), (9, 1025)],
    "long": [(128, 4096)],
    "large": [(4096, 4096)],
}


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument("--dtype",choices=DTYPES,default="fp16")
    parser.add_argument("--case",choices=CASE_SHAPES,default="medium")
    parser.add_argument("--samples",type=int,default=30)
    parser.add_argument("--order-seed",type=int,default=42)

    args = parser.parse_args()

    if args.samples <= 0:
        parser.error("--samples must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    if (args.dtype == "bf16" and not torch.cuda.is_bf16_supported()):
        raise RuntimeError("BF16 unavailable")

    dtype = DTYPES[args.dtype]
    metadata = collect_environment_metadata()
    order_rng = random.Random(args.order_seed)

    print("Environment")
    print("-----------")
    print("PyTorch:",metadata["pytorch_version"])
    print("CUDA:",metadata["pytorch_cuda_version"])
    print("GPU:",metadata["device_name"])
    print("dtype:",args.dtype)
    print("case:",args.case)
    print()

    print(
        f"{'Shape':>12} "
        f"{'Implementation':>16} "
        f"{'Median us':>12} "
        f"{'P90 us':>12} "
        f"{'CV %':>9} "
        f"{'vs Unfused':>12} "
        f"{'MaxAbs':>12}"
    )

    results = []

    with torch.inference_mode():
        for shape in CASE_SHAPES[args.case]:
            torch.manual_seed(42)

            input_tensor = torch.randn(shape,device="cuda",dtype=dtype)
            residual = torch.randn_like(input_tensor)
            weight = torch.randn(shape[-1],device="cuda",dtype=dtype)

            implementations = {
                "unfused_scalar": partial(
                    add_rms_norm_unfused,input_tensor,residual,weight,vectorized=False,
                ),
                "unfused_vec": partial(
                    add_rms_norm_unfused,input_tensor,residual,weight,vectorized=True,
                ),
                "fused_reread": partial(
                    fused_add_rms_norm,input_tensor,residual,weight,cache_values=False,
                ),
                "fused_cache": partial(
                    fused_add_rms_norm,input_tensor,residual,weight,cache_values=True,
                ),
            }

            expected_output, expected_residual = (
                fused_add_rms_norm_reference(input_tensor,residual,weight)
            )

            errors = {}

            for name, implementation in implementations.items():
                actual_output, actual_residual = implementation()

                assert_tensors_close(actual_output,expected_output)
                assert_tensors_close(
                    actual_residual,expected_residual,rtol=0.0,atol=0.0,
                )

                errors[name] = tensor_error_metrics(actual_output,expected_output)

                del actual_output
                del actual_residual

            del expected_output
            del expected_residual

            measurement_order = list(implementations)
            order_rng.shuffle(measurement_order)

            iterations_per_sample = ( 100 if input_tensor.numel() <= 131072 else 20 )

            timings = {}

            for name in measurement_order:
                implementation = implementations[name]

                # 复用原有返回 Tensor 的计时接口。
                # 算子仍计算两个输出；这里只把第一个返回给计时工具。
                timed_function = ( lambda function=implementation: function()[0] )

                timings[name] = benchmark_cuda_callable(
                    timed_function,
                    warmup_iterations=30,
                    samples=args.samples,
                    iterations_per_sample=iterations_per_sample,
                )

            shape_text = f"{shape[0]}x{shape[1]}"

            for name in implementations:
                timing = timings[name]
                speedup = ( timings["unfused_scalar"].median_ms / timing.median_ms )

                print(
                    f"{shape_text:>12} "
                    f"{name:>16} "
                    f"{timing.median_ms * 1000:>12.3f} "
                    f"{timing.p90_ms * 1000:>12.3f} "
                    f"{timing.coefficient_of_variation * 100:>9.2f} "
                    f"{speedup:>12.3f} "
                    f"{errors[name].max_absolute_error:>12.3e}"
                )

            cache_eligible = shape[-1] <= 1024

            print("满足缓存路径行宽条件：",cache_eligible)
            print(
                "fused_cache 相对 unfused_vec：",
                f"{timings['unfused_vec'].median_ms / timings['fused_cache'].median_ms:.3f}x",
            )
            print()

            results.append(
                {
                    "shape": list(shape),
                    "cache_eligible": cache_eligible,
                    "measurement_order": measurement_order,
                    "iterations_per_sample": iterations_per_sample,
                    "implementations": {
                        name: {
                            **timing.to_dict(),
                            "output_errors": vars(errors[name]),
                        }
                        for name, timing in timings.items()
                    },
                }
            )

            del implementations
            del implementation
            del timed_function
            del input_tensor
            del residual
            del weight

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")

    output_path = (
        Path("benchmarks/results/raw") /
        f"fused_rmsnorm_{args.dtype}_{args.case}_{timestamp}.json"
    )

    save_json(
        {
            "benchmark": "fused_add_rms_norm",
            "semantics": "round_residual_before_rmsnorm",
            "out_of_place": True,
            "dtype": args.dtype,
            "case": args.case,
            "samples": args.samples,
            "order_seed": args.order_seed,
            "metadata": metadata,
            "cases": results,
        },
        output_path,
    )

    print("Raw result:",output_path)


if __name__ == "__main__":
    main()