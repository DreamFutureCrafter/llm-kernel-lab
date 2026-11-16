from __future__ import annotations

import argparse
import random
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import torch

from benchmarks.bench_decode_attention import DTYPES
from benchmarks.benchmark_utils import (
    benchmark_cuda_callable,
    collect_environment_metadata,
    save_json,
)
from llm_kernel_lab import (
    decode_attention_gqa,
    decode_attention_gqa_reference,
    decode_attention_online,
)
from llm_kernel_lab.validation import assert_tensors_close, tensor_error_metrics


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CASES = {
    "mha_uniform": (8, 8, [2048] * 4),
    "gqa_uniform": (8, 2, [2048] * 4),
    "gqa_mixed": (8, 2, [1, 65, 511, 2048]),
}


def make_gqa_workload(case, dtype, num_splits):
    num_query_heads, num_kv_heads, lengths_list = CASES[case]
    batch_size = len(lengths_list)
    capacity = 2048
    head_dim = 128

    torch.manual_seed(18)

    query = torch.randn(
        (batch_size, 1, num_query_heads, head_dim),
        device="cuda",
        dtype=dtype,
    )
    keys = torch.randn(
        (batch_size, capacity, num_kv_heads, head_dim),
        device="cuda",
        dtype=dtype,
    )
    values = torch.randn_like(keys)
    lengths = torch.tensor(lengths_list, dtype=torch.int64, device="cpu")

    inputs = (query, keys, values, lengths)

    operations = {
        "direct": partial(decode_attention_gqa, *inputs, num_splits)
    }

    group_size = num_query_heads // num_kv_heads

    if group_size > 1:
        expanded_keys = keys.repeat_interleave(group_size, dim=2)
        expanded_values = values.repeat_interleave(group_size, dim=2)

        operations["expanded"] = partial(
            decode_attention_gqa,
            query,
            expanded_keys,
            expanded_values,
            lengths,
            num_splits,
        )
    else:
        operations["day17_mha"] = partial(
            decode_attention_online,
            query,
            keys,
            values,
            lengths_list[0],
            num_splits,
        )

    return inputs, operations


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=CASES, default="gqa_mixed")
    parser.add_argument("--dtype", choices=DTYPES, default="fp16")
    parser.add_argument("--num-splits", type=int, choices=[1, 4, 8], default=4)
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--order-seed", type=int, default=42)
    args = parser.parse_args()

    if args.samples <= 0 or not torch.cuda.is_available():
        parser.error("positive samples and CUDA are required")

    inputs, operations = make_gqa_workload(
        args.case, DTYPES[args.dtype], args.num_splits
    )
    query, keys, values, lengths = inputs
    expected = decode_attention_gqa_reference(*inputs)

    group_size = query.size(2) // keys.size(2)
    cache_bytes = (keys.numel() + values.numel()) * keys.element_size()
    comparator = "expanded" if group_size > 1 else "day17_mha"

    order = list(operations)
    random.Random(args.order_seed).shuffle(order)

    payload = {
        "environment": collect_environment_metadata(),
        "case": args.case,
        "dtype": args.dtype,
        "num_splits": args.num_splits,
        "query_shape": list(query.shape),
        "cache_shape": list(keys.shape),
        "valid_lengths": lengths.tolist(),
        "input_seed": 18,
        "order_seed": args.order_seed,
        "execution_order": order,
        "comparator": comparator,
        "samples": args.samples,
        "warmup_iterations": 30,
        "iterations_per_sample": 20,
        "direct_cache_bytes": cache_bytes,
        "expanded_equivalent_bytes": cache_bytes * group_size,
        "timing": "CUDA Events around repeated calls; KV expansion outside timing",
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
            iterations_per_sample=20,
        )
        payload["results"][name] = {
            "timing": timing.to_dict(),
            "max_abs": error.max_absolute_error,
        }

    comparator_ms = payload["results"][comparator]["timing"]["median_ms"]

    print("GPU:", payload["environment"]["device_name"])
    print("Case:", args.case, "splits:", args.num_splits)
    print("Q:", tuple(query.shape), "KV:", tuple(keys.shape))
    print("Lengths:", lengths.tolist(), "order:", order)
    print("Comparator:", comparator)
    print(
        "K+V MiB direct / expanded equivalent:",
        cache_bytes / 2**20,
        cache_bytes * group_size / 2**20,
    )
    print("impl           Median(us)   P90(us)   CV(%)   vsComp      MaxAbs")

    for name in operations:
        result = payload["results"][name]
        timing = result["timing"]
        ratio = comparator_ms / timing["median_ms"]
        result["speedup_vs_comparator"] = ratio

        print(
            f"{name:>10} "
            f"{1000 * timing['median_ms']:12.3f} "
            f"{1000 * timing['p90_ms']:9.3f} "
            f"{100 * timing['coefficient_of_variation']:7.2f} "
            f"{ratio:8.3f} "
            f"{result['max_abs']:11.3e}"
        )

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output_path = (
        PROJECT_ROOT
        / "benchmarks"
        / "results"
        / "raw"
        / f"day18_gqa_{args.case}_{args.dtype}_s{args.num_splits}_{timestamp}.json"
    )

    save_json(payload, output_path)
    print("Raw result:", output_path)


if __name__ == "__main__":
    main()