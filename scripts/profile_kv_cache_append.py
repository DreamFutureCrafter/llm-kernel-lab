from __future__ import annotations

import argparse

import torch

from benchmarks.bench_kv_cache_append import CASES, DTYPES, make_inputs
from llm_kernel_lab import kv_cache_append_, kv_cache_append_reference_


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--impl", choices=["torch", "cuda"], required=True)
    parser.add_argument("--case", choices=CASES, default="decode8")
    parser.add_argument("--dtype", choices=DTYPES, default="fp16")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--nsys-capture", action="store_true")
    args = parser.parse_args()

    if args.warmup < 0 or args.repeat <= 0:
        parser.error("invalid warmup or repeat")
    if not torch.cuda.is_available():
        parser.error("CUDA is required")

    inputs = make_inputs(args.case, DTYPES[args.dtype])
    operation = kv_cache_append_ if args.impl == "cuda" else kv_cache_append_reference_
    range_name = f"measure_kv_append_{args.impl}_{args.dtype}_{args.case}"

    for _ in range(args.warmup):
        operation(*inputs)
    torch.cuda.synchronize()

    if args.nsys_capture:
        torch.cuda.profiler.start()

    torch.cuda.nvtx.range_push(range_name)
    try:
        for _ in range(args.repeat):
            operation(*inputs)
        torch.cuda.synchronize()
    finally:
        torch.cuda.nvtx.range_pop()
        if args.nsys_capture:
            torch.cuda.profiler.stop()

    print("NVTX:", range_name)
    print("Input:", tuple(inputs[0].shape), "Cache:", tuple(inputs[2].shape))
    print("start_pos:", inputs[4], "repeat:", args.repeat)
    print("Predicted CUDA grid:", (inputs[0].numel() + 255) // 256)
    print("CUDA block:", 256)


if __name__ == "__main__":
    main()