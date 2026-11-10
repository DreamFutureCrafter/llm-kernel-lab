from __future__ import annotations

import argparse
import torch

from benchmarks.bench_kv_cache_append import DTYPES
from benchmarks.bench_fused_rope_kv_cache import FUSION_CASES, make_workload


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--impl", choices=["split_scalar", "split_vector", "fused"], required=True
    )
    parser.add_argument("--case", choices=FUSION_CASES, default="prefill")
    parser.add_argument("--dtype", choices=DTYPES, default="fp16")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--nsys-capture", action="store_true")
    args = parser.parse_args()

    if args.warmup < 0 or args.repeat <= 0 or not torch.cuda.is_available():
        parser.error("CUDA, nonnegative warmup and positive repeat are required")

    tensors, operations = make_workload(args.case, DTYPES[args.dtype])
    key, _, key_cache, _, _, _, start_pos = tensors
    operation = operations[args.impl]
    range_name = f"measure_rope_kv_{args.impl}_{args.dtype}_{args.case}"

    for _ in range(args.warmup):
        operation()
    torch.cuda.synchronize()

    if args.nsys_capture:
        torch.cuda.profiler.start()
    torch.cuda.nvtx.range_push(range_name)
    try:
        for _ in range(args.repeat):
            operation()
        torch.cuda.synchronize()
    finally:
        torch.cuda.nvtx.range_pop()
        if args.nsys_capture:
            torch.cuda.profiler.stop()

    elements_per_group = 16 // key.element_size()
    if key.size(3) % elements_per_group:
        elements_per_group = 2
    num_groups = key.numel() // elements_per_group

    print("NVTX:", range_name)
    print("Input:", tuple(key.shape), "Cache:", tuple(key_cache.shape))
    print("start_pos:", start_pos, "repeat:", args.repeat)
    print("Predicted fused grid:", (num_groups + 255) // 256, "block:", 256)


if __name__ == "__main__":
    main()