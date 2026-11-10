from __future__ import annotations

import argparse
import random
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import torch

from benchmarks.bench_kv_cache_append import DTYPES, make_inputs
from benchmarks.benchmark_utils import (
    benchmark_cuda_callable, collect_environment_metadata, save_json,
)
from llm_kernel_lab import (
    build_rope_cache, fused_rope_kv_cache_append_, kv_cache_append_,
    rope_optimized, rope_reference,
)
from llm_kernel_lab.validation import assert_tensors_close, tensor_error_metrics


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FUSION_CASES = ("decode1", "decode8", "prefill")


def make_workload(case, dtype):
    key, value, key_cache, value_cache, start_pos = make_inputs(case, dtype)
    cos_cache, sin_cache = build_rope_cache(
        start_pos + key.size(1), key.size(3)
    )

    def split(vectorized):
        rotated = rope_optimized(
            key, cos_cache, sin_cache, start_pos, vectorized=vectorized
        )
        kv_cache_append_(rotated, value, key_cache, value_cache, start_pos)
        return key_cache

    def fused():
        fused_rope_kv_cache_append_(
            key, value, key_cache, value_cache, cos_cache, sin_cache, start_pos
        )
        return key_cache

    operations = {
        "split_scalar": partial(split, False),
        "split_vector": partial(split, True),
        "fused": fused,
    }
    tensors = (key, value, key_cache, value_cache, cos_cache, sin_cache, start_pos)
    return tensors, operations


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=FUSION_CASES, default="prefill")
    parser.add_argument("--dtype", choices=DTYPES, default="fp16")
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--order-seed", type=int, default=42)
    args = parser.parse_args()
    if args.samples <= 0 or not torch.cuda.is_available():
        parser.error("positive samples and CUDA are required")

    tensors, operations = make_workload(args.case, DTYPES[args.dtype])
    key, value, key_cache, value_cache, cos_cache, sin_cache, start_pos = tensors
    end_pos = start_pos + key.size(1)
    expected = rope_reference(key.float(), cos_cache, sin_cache, start_pos).to(key.dtype)

    order = list(operations)
    random.Random(args.order_seed).shuffle(order)
    iterations = 20 if args.case == "prefill" else 100
    key_bytes = key.numel() * key.element_size()

    payload = {
        "environment": collect_environment_metadata(),
        "case": args.case,
        "dtype": args.dtype,
        "input_shape": list(key.shape),
        "cache_shape": list(key_cache.shape),
        "start_pos": start_pos,
        "input_seed": 42,
        "order_seed": args.order_seed,
        "execution_order": order,
        "warmup_iterations": 30,
        "samples": args.samples,
        "iterations_per_sample": iterations,
        "timing_method": "CUDA Events around repeated complete calls",
        "cache_policy": "preallocated, fixed write interval",
        "cache_generation_in_timing": False,
        "logical_kv_bytes_excluding_trig": {
            "split": 6 * key_bytes,
            "fused": 4 * key_bytes,
            "saved_intermediate_key": 2 * key_bytes,
        },
        "results": {},
    }

    for name in order:
        key_cache.fill_(-17)
        value_cache.fill_(23)
        operation = operations[name]
        operation()

        actual = key_cache[:, start_pos:end_pos]
        assert_tensors_close(actual, expected)
        assert torch.equal(value_cache[:, start_pos:end_pos], value)
        for cache, sentinel in ((key_cache, -17), (value_cache, 23)):
            assert (cache[:, :start_pos] == sentinel).all().item()
            assert (cache[:, end_pos:] == sentinel).all().item()

        error = tensor_error_metrics(actual, expected)
        timing = benchmark_cuda_callable(
            operation, warmup_iterations=30, samples=args.samples,
            iterations_per_sample=iterations,
        )
        payload["results"][name] = {
            "timing": timing.to_dict(),
            "key_max_abs": error.max_absolute_error,
            "key_mean_abs": error.mean_absolute_error,
        }

    results = payload["results"]
    scalar_ms = results["split_scalar"]["timing"]["median_ms"]
    vector_ms = results["split_vector"]["timing"]["median_ms"]
    fused_ms = results["fused"]["timing"]["median_ms"]
    payload["fused_speedup_vs_faster_split"] = min(scalar_ms, vector_ms) / fused_ms

    print("GPU:", payload["environment"]["device_name"])
    print("Input:", tuple(key.shape), "Cache:", tuple(key_cache.shape))
    print("dtype:", args.dtype, "start_pos:", start_pos, "order:", order)
    print("Saved logical intermediate K bytes:", 2 * key_bytes)
    print("Implementation    Median(us)    P90(us)    CV(%)   vsSplitScalar   K_MaxAbs")

    for name in operations:
        timing = results[name]["timing"]
        speedup = scalar_ms / timing["median_ms"]
        results[name]["speedup_vs_split_scalar"] = speedup
        print(
            f"{name:>14} {timing['median_ms']*1000:>12.3f} "
            f"{timing['p90_ms']*1000:>10.3f} "
            f"{timing['coefficient_of_variation']*100:>8.2f} "
            f"{speedup:>15.3f} {results[name]['key_max_abs']:>10.3e}"
        )

    print("Fused vs faster tested split:",
          f"{payload['fused_speedup_vs_faster_split']:.3f}x")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = (
        PROJECT_ROOT / "benchmarks" / "results" / "raw"
        / f"day15_fused_rope_kv_{args.dtype}_{args.case}_{timestamp}.json"
    )
    save_json(payload, path)
    print("Raw result:", path)


if __name__ == "__main__":
    main()