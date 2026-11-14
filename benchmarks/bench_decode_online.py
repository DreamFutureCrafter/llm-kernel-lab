from __future__ import annotations

import argparse
import random
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import torch

from benchmarks.bench_decode_attention import CASES, DTYPES, make_workload
from benchmarks.benchmark_utils import (
    benchmark_cuda_callable,
    collect_environment_metadata,
    save_json,
)
from llm_kernel_lab import (
    decode_attention_online,
    decode_attention_reference,
)
from llm_kernel_lab.validation import (
    assert_tensors_close,
    tensor_error_metrics,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def make_online_workload(case, dtype):
    inputs, previous_operations = make_workload(case, dtype)

    operations = {
        "cuda_baseline": previous_operations["cuda_baseline"],
    }

    for num_splits in [1, 4, 8]:
        operations[f"online_{num_splits}"] = partial(
            decode_attention_online,
            *inputs,
            num_splits=num_splits,
        )

    operations["torch_sdpa"] = previous_operations["torch_sdpa"]

    return inputs, operations


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=CASES, default="long")
    parser.add_argument("--dtype", choices=DTYPES, default="fp16")
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--order-seed", type=int, default=42)
    args = parser.parse_args()

    if args.samples <= 0 or not torch.cuda.is_available():
        parser.error("positive samples and CUDA are required")

    inputs, operations = make_online_workload(
        args.case, DTYPES[args.dtype]
    )
    query, key_cache, _, valid_length = inputs

    expected = decode_attention_reference(*inputs)
    num_rows = query.size(0) * query.size(2)
    head_dim = query.size(3)

    order = list(operations)
    random.Random(args.order_seed).shuffle(order)

    iterations = 20 if valid_length >= 512 else 100

    workspace_bytes = {
        "cuda_baseline": 2 * num_rows * valid_length * 4,
        "online_1": 0,
        "online_4": num_rows * 4 * (head_dim + 2) * 4,
        "online_8": num_rows * 8 * (head_dim + 2) * 4,
        "torch_sdpa": None,
    }

    payload = {
        "environment": collect_environment_metadata(),
        "case": args.case,
        "dtype": args.dtype,
        "query_shape": list(query.shape),
        "cache_shape": list(key_cache.shape),
        "valid_length": valid_length,
        "input_seed": 42,
        "order_seed": args.order_seed,
        "execution_order": order,
        "samples": args.samples,
        "warmup_iterations": 30,
        "iterations_per_sample": iterations,
        "timing_method": "CUDA Events around repeated complete calls",
        "workload": "same query and cache prefix on every iteration",
        "tile_tokens": 64,
        "threads_per_block": 256,
        "workspace_bytes": workspace_bytes,
        "workspace_definition": (
            "explicit global temporary tensors; "
            "excludes output, allocator reserve and shared memory; "
            "SDPA internal workspace is not measured"
        ),
        "results": {},
    }

    for name in order:
        operation = operations[name]

        actual = operation()
        assert_tensors_close(actual, expected)
        error = tensor_error_metrics(actual, expected)
        del actual

        timing = benchmark_cuda_callable(
            operation,
            warmup_iterations=30,
            samples=args.samples,
            iterations_per_sample=iterations,
        )

        payload["results"][name] = {
            "timing": timing.to_dict(),
            "max_absolute_error": error.max_absolute_error,
            "mean_absolute_error": error.mean_absolute_error,
        }

    results = payload["results"]
    baseline_ms = results["cuda_baseline"]["timing"]["median_ms"]
    online_one_ms = results["online_1"]["timing"]["median_ms"]
    sdpa_ms = results["torch_sdpa"]["timing"]["median_ms"]

    print("GPU:", payload["environment"]["device_name"])
    print("Query:", tuple(query.shape), "Cache:", tuple(key_cache.shape))
    print("Valid length:", valid_length, "Order:", order)
    print(
        "Implementation    Median(us)   P90(us)   CV(%) "
        "vsBase  vsOnline1  vsSDPA     MaxAbs"
    )

    for name in operations:
        result = results[name]
        timing = result["timing"]
        median_ms = timing["median_ms"]

        result["speedup_vs_baseline"] = baseline_ms / median_ms
        result["speedup_vs_online_1"] = online_one_ms / median_ms
        result["speedup_vs_sdpa"] = sdpa_ms / median_ms

        print(
            f"{name:>14} "
            f"{median_ms * 1000:>11.3f} "
            f"{timing['p90_ms'] * 1000:>9.3f} "
            f"{timing['coefficient_of_variation'] * 100:>7.2f} "
            f"{result['speedup_vs_baseline']:>6.3f} "
            f"{result['speedup_vs_online_1']:>10.3f} "
            f"{result['speedup_vs_sdpa']:>7.3f} "
            f"{result['max_absolute_error']:>10.3e}"
        )

    print("Explicit global workspace:", workspace_bytes)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output_path = (
        PROJECT_ROOT
        / "benchmarks"
        / "results"
        / "raw"
        / f"day17_decode_online_{args.dtype}_{args.case}_{timestamp}.json"
    )

    save_json(payload, output_path)
    print("Raw result:", output_path)


if __name__ == "__main__":
    main()