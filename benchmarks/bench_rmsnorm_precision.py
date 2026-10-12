import argparse
import random

from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as functional

from benchmarks.benchmark_utils import benchmark_cuda_callable,collect_environment_metadata,save_json
from llm_kernel_lab import rms_norm_block, rms_norm_reference, rms_norm_warp
from llm_kernel_lab.validation import assert_tensors_close, tensor_error_metrics


DTYPES = {
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}

CASE_SHAPES = {
    "short": [(4096, 32),(4096, 128),],
    "irregular": [(512, 257),],
    "medium": [(4096, 1024),],
    "long": [(128, 4096),],
    "large": [(8192, 4096),],
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dtype", choices=DTYPES, default="fp16")
    parser.add_argument("--case", choices=[*CASE_SHAPES, "all"], default="medium")
    parser.add_argument("--samples",type=int,default=30,)
    parser.add_argument("--order-seed",type=int,default=42,)
    args = parser.parse_args()

    if args.samples <= 0:
        parser.error("--samples must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    if (args.dtype == "bf16" and not torch.cuda.is_bf16_supported()):
        raise RuntimeError("BF16 unavailable")

    dtype = DTYPES[args.dtype]

    if args.case == "all":
        shapes = [
            shape
            for group_shapes in CASE_SHAPES.values()
            for shape in group_shapes
        ]
    else:
        shapes = CASE_SHAPES[args.case]

    metadata = collect_environment_metadata()

    print("Environment")
    print("-----------")
    print("PyTorch:", metadata["pytorch_version"])
    print("PyTorch CUDA:", metadata["pytorch_cuda_version"])
    print("GPU:", metadata["device_name"])
    print("Compute capability:", metadata["compute_capability"])
    print("dtype:", args.dtype)
    print("case:", args.case)
    print("samples:", args.samples)
    print()

    print(
        f"{'Shape':>12} "
        f"{'Implementation':>15} "
        f"{'Median us':>12} "
        f"{'P90 us':>12} "
        f"{'CV %':>9} "
        f"{'vs Torch':>10} "
        f"{'MaxAbs':>12}"
    )

    results = []
    order_rng = random.Random(args.order_seed)

    with torch.inference_mode():
        for shape in shapes:
            torch.manual_seed(42)
            input_tensor = torch.randn(shape,device="cuda",dtype=dtype)
            weight = torch.randn(shape[-1], device="cuda", dtype=dtype)

            expected = rms_norm_reference(input_tensor, weight)
            implementations = {
                "torch": partial(functional.rms_norm, input_tensor,(shape[-1],), weight,eps=1e-6,),
                "block": partial(rms_norm_block, input_tensor, weight),
                "warp_scalar": partial(rms_norm_warp, input_tensor, weight, vectorized=False,),
                "warp_vec": partial(rms_norm_warp,input_tensor, weight,vectorized=True,),
            }

            errors = {}
            for name, implementation in implementations.items():
                actual = implementation()
                assert_tensors_close(actual,expected)
                errors[name] = tensor_error_metrics(actual,expected)

                del actual

            del expected

            measurement_order = list(implementations)
            order_rng.shuffle(measurement_order)

            iterations_per_sample = (100 if input_tensor.numel() <= 131072 else 20)

            timings = {}
            for name in measurement_order:
                timings[name] = benchmark_cuda_callable(
                    implementations[name],
                    warmup_iterations=30,
                    samples=args.samples,
                    iterations_per_sample=iterations_per_sample,
                )

            shape_text = f"{shape[0]}x{shape[1]}"

            for name in implementations:
                timing = timings[name]
                speedup_over_torch = timings["torch"].median_ms / timing.median_ms
                print(
                    f"{shape_text:>12} "
                    f"{name:>15} "
                    f"{timing.median_ms * 1000:>12.3f} "
                    f"{timing.p90_ms * 1000:>12.3f} "
                    f"{timing.coefficient_of_variation * 100:>9.2f} "
                    f"{speedup_over_torch:>10.3f} "
                    f"{errors[name].max_absolute_error:>12.3e}"
                )

            vector_eligible = (
                shape[-1] * input_tensor.element_size() % 16 == 0
                and input_tensor.data_ptr() % 16 == 0
                and weight.data_ptr() % 16 == 0
            )
            vector_speedup_over_scalar = timings["warp_scalar"].median_ms / timings["warp_vec"].median_ms
            
            print(
                "向量路径输入条件：",
                vector_eligible,
                "向量请求版本相对标量加速比：",
                f"{vector_speedup_over_scalar:.3f}",
            )
            print()

            results.append(
                {
                    "shape": list(shape),
                    "vector_eligible": vector_eligible,
                    "measurement_order": measurement_order,
                    "iterations_per_sample": iterations_per_sample,
                    "vector_speedup_over_scalar": (
                        vector_speedup_over_scalar
                    ),
                    "implementations": {
                        name: {
                            **timing.to_dict(),
                            "errors": vars(errors[name]),
                        }
                        for name, timing in timings.items()
                    },
                }
            )

            del implementations
            del input_tensor
            del weight

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")

    output_path = (
        Path("benchmarks/results/raw") /
        f"rmsnorm_{args.dtype}_{args.case}_{timestamp}.json"
    )

    save_json(
        {
            "benchmark": "rmsnorm_precision",
            "dtype": args.dtype,
            "case": args.case,
            "samples": args.samples,
            "order_seed": args.order_seed,
            "metadata": metadata,
            "cases": results,
        },
        output_path,
    )

    print("Raw result:", output_path)

if __name__ == "__main__":
    main()