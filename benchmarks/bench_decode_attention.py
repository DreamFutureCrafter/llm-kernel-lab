from __future__ import annotations

import argparse
import random
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F

from benchmarks.benchmark_utils import (
    benchmark_cuda_callable, collect_environment_metadata, save_json,
)
from llm_kernel_lab import decode_attention_baseline, decode_attention_reference
from llm_kernel_lab.validation import assert_tensors_close, tensor_error_metrics


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}

# B, H, D, valid_length, cache capacity
CASES = {
    "short": (1, 8, 128, 32, 2048),
    "medium": (1, 8, 128, 512, 2048),
    "long": (1, 8, 128, 2048, 2048),
    "batch8": (8, 8, 128, 2048, 2048),
}


def sdpa_output(query_tensor, key_cache, value_cache, valid_length):
    batch_size = query_tensor.size(0)
    query = query_tensor.transpose(1, 2)
    keys = key_cache[:batch_size, :valid_length].transpose(1, 2)
    values = value_cache[:batch_size, :valid_length].transpose(1, 2)
    result = F.scaled_dot_product_attention(
        query, keys, values, dropout_p=0.0, is_causal=False
    )
    return result.transpose(1, 2).contiguous()


def make_workload(case, dtype):
    batch_size, num_heads, head_dim, valid_length, capacity = CASES[case]
    torch.manual_seed(42)
    query = torch.randn((batch_size, 1, num_heads, head_dim), device="cuda", dtype=dtype)
    key_cache = torch.randn(
        (batch_size, capacity, num_heads, head_dim), device="cuda", dtype=dtype
    )
    value_cache = torch.randn_like(key_cache)

    inputs = (query, key_cache, value_cache, valid_length)
    operations = {
        "torch_reference": partial(decode_attention_reference, *inputs),
        "cuda_baseline": partial(decode_attention_baseline, *inputs),
        "torch_sdpa": partial(sdpa_output, *inputs),
    }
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

    inputs, operations = make_workload(args.case, DTYPES[args.dtype])
    query, key_cache, _, valid_length = inputs
    batch_size, _, num_heads, head_dim = query.shape
    expected = operations["torch_reference"]()
    order = list(operations)
    random.Random(args.order_seed).shuffle(order)
    iterations = 20 if valid_length >= 512 else 100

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
        "iterations_per_sample": iterations,
        "warmup_iterations": 30,
        "timing_method": "CUDA Events around repeated complete calls",
        "workload": "same query and cache prefix on every iteration",
        "sdpa_backend": "PyTorch automatic selection",
        "baseline_workspace_bytes": 2 * batch_size * num_heads * valid_length * 4,
        "valid_kv_payload_bytes": (
            2 * batch_size * num_heads * valid_length * head_dim * query.element_size()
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
            operation, warmup_iterations=30, samples=args.samples,
            iterations_per_sample=iterations,
        )
        payload["results"][name] = {
            "timing": timing.to_dict(),
            "max_absolute_error": error.max_absolute_error,
            "mean_absolute_error": error.mean_absolute_error,
        }

    results = payload["results"]
    reference_ms = results["torch_reference"]["timing"]["median_ms"]
    sdpa_ms = results["torch_sdpa"]["timing"]["median_ms"]

    print("GPU:", payload["environment"]["device_name"])
    print("Query:", tuple(query.shape), "Cache:", tuple(key_cache.shape))
    print("Valid length:", valid_length, "Order:", order)
    print("Score + probability workspace:", payload["baseline_workspace_bytes"], "bytes")
    print("Implementation     Median(us)    P90(us)    CV(%)   vsRef   vsSDPA     MaxAbs")

    for name in operations:
        result = results[name]
        timing = result["timing"]
        median_ms = timing["median_ms"]
        result["speedup_vs_reference"] = reference_ms / median_ms
        result["speedup_vs_sdpa"] = sdpa_ms / median_ms
        print(
            f"{name:>15} {median_ms * 1000:>12.3f} "
            f"{timing['p90_ms'] * 1000:>10.3f} "
            f"{timing['coefficient_of_variation'] * 100:>8.2f} "
            f"{result['speedup_vs_reference']:>7.3f} "
            f"{result['speedup_vs_sdpa']:>8.3f} "
            f"{result['max_absolute_error']:>10.3e}"
        )

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output_path = (
        PROJECT_ROOT / "benchmarks" / "results" / "raw"
        / f"day16_decode_{args.dtype}_{args.case}_{timestamp}.json"
    )
    save_json(payload, output_path)
    print("Raw result:", output_path)


if __name__ == "__main__":
    main()