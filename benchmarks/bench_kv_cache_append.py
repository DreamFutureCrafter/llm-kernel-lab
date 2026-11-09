from __future__ import annotations

import argparse
import random
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import torch

from benchmarks.benchmark_utils import benchmark_cuda_callable
from benchmarks.benchmark_utils import collect_environment_metadata
from benchmarks.benchmark_utils import effective_bandwidth_gbps, save_json
from llm_kernel_lab import kv_cache_append_, kv_cache_append_reference_


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DTYPES = {
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}

# 每项为 (输入 shape, cache 序列容量, 起始位置)。
CASES = {
    "decode1": ((1, 1, 8, 128), 2048, 1535),
    "decode8": ((8, 1, 8, 128), 2048, 1535),
    "prefill": ((8, 512, 8, 128), 2048, 128),
    "irregular": ((2, 7, 3, 5), 32, 13),
}


def make_inputs(case, dtype):
    shape, max_sequence_length, start_pos = CASES[case]
    batch_size, _, num_kv_heads, head_dim = shape
    torch.manual_seed(42)
    key_tensor = torch.randn(shape, device="cuda", dtype=dtype)
    value_tensor = torch.randn_like(key_tensor)
    cache_shape = (batch_size, max_sequence_length, num_kv_heads, head_dim)
    key_cache = torch.full(cache_shape, -17, device="cuda", dtype=dtype)
    value_cache = torch.full_like(key_cache, 23)
    return key_tensor, value_tensor, key_cache, value_cache, start_pos


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=CASES, default="prefill")
    parser.add_argument("--dtype", choices=DTYPES, default="fp16")
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--order-seed", type=int, default=42)
    args = parser.parse_args()
    if args.samples <= 0 or not torch.cuda.is_available():
        parser.error("positive samples and CUDA are required")

    key_tensor, value_tensor, key_cache, value_cache, start_pos = make_inputs(
        args.case, DTYPES[args.dtype]
    )

    expected_key = key_cache.clone()
    expected_value = value_cache.clone()
    kv_cache_append_reference_(
        key_tensor, value_tensor, expected_key, expected_value, start_pos
    )

    implementations = {
        "torch_copy": kv_cache_append_reference_,
        "cuda_append": kv_cache_append_,
    }
    order = list(implementations)
    random.Random(args.order_seed).shuffle(order)

    logical_bytes = 4 * key_tensor.numel() * key_tensor.element_size()
    iterations = 20 if args.case == "prefill" else 100
    payload = {
        "environment": collect_environment_metadata(),
        "case": args.case,
        "dtype": args.dtype,
        "input_shape": list(key_tensor.shape),
        "cache_shape": list(key_cache.shape),
        "start_pos": start_pos,
        "input_seed": 42,
        "order_seed": args.order_seed,
        "execution_order": order,
        "samples": args.samples,
        "warmup_iterations": 30,
        "iterations_per_sample": iterations,
        "logical_bytes": logical_bytes,
        "timing_method": "CUDA Events around repeated Python calls",
        "cache_policy": "preallocated; same destination region on each call",
        "results": {},
    }

    for name in order:
        key_cache.fill_(-17)
        value_cache.fill_(23)
        operation = partial(
            implementations[name],
            key_tensor, value_tensor, key_cache, value_cache, start_pos,
        )
        operation()
        assert torch.equal(key_cache, expected_key)
        assert torch.equal(value_cache, expected_value)

        # 现有计时工具按 callable -> Tensor 编写。
        # 返回已有 cache 的引用，不分配新 Tensor，也不在循环内 clone。
        def timed_call():
            operation()
            return key_cache

        timing = benchmark_cuda_callable(
            timed_call,
            warmup_iterations=30,
            samples=args.samples,
            iterations_per_sample=iterations,
        )
        payload["results"][name] = {
            "timing": timing.to_dict(),
            "effective_gbps": effective_bandwidth_gbps(
                logical_bytes, timing.median_ms
            ),
        }

    baseline_ms = payload["results"]["torch_copy"]["timing"]["median_ms"]
    print("GPU:", payload["environment"]["device_name"])
    print("Input:", tuple(key_tensor.shape), "Cache:", tuple(key_cache.shape))
    print("dtype:", args.dtype, "start_pos:", start_pos, "order:", order)
    print("Logical bytes per call:", logical_bytes)
    print("Implementation   Median(us)    P90(us)    CV(%)    GB/s    vsTorch")

    for name in implementations:
        result = payload["results"][name]
        timing = result["timing"]
        speedup = baseline_ms / timing["median_ms"]
        result["speedup_vs_torch"] = speedup
        print(
            f"{name:>14} {timing['median_ms'] * 1000:>12.3f} "
            f"{timing['p90_ms'] * 1000:>10.3f} "
            f"{timing['coefficient_of_variation'] * 100:>8.2f} "
            f"{result['effective_gbps']:>8.2f} {speedup:>9.3f}"
        )

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = (
        PROJECT_ROOT / "benchmarks" / "results" / "raw"
        / f"day14_kv_append_{args.dtype}_{args.case}_{timestamp}.json"
    )
    save_json(payload, path)
    print("Raw result:", path)


if __name__ == "__main__":
    main()