from __future__ import annotations

import argparse

import torch

from benchmarks.bench_decode_attention import CASES, DTYPES, make_workload


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--impl", choices=["cuda_baseline", "torch_sdpa"], default="cuda_baseline"
    )
    parser.add_argument("--case", choices=CASES, default="long")
    parser.add_argument("--dtype", choices=DTYPES, default="fp16")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--nsys-capture", action="store_true")
    args = parser.parse_args()

    if args.warmup < 0 or args.repeat <= 0 or not torch.cuda.is_available():
        parser.error("CUDA, nonnegative warmup and positive repeat are required")

    inputs, operations = make_workload(args.case, DTYPES[args.dtype])
    operation = operations[args.impl]
    query, _, _, valid_length = inputs
    num_rows = query.size(0) * query.size(2)
    range_name = f"measure_decode_{args.impl}_{args.dtype}_{args.case}"

    for _ in range(args.warmup):
        output = operation()
    torch.cuda.synchronize()

    if args.nsys_capture:
        torch.cuda.profiler.start()
    torch.cuda.nvtx.range_push(range_name)
    try:
        for _ in range(args.repeat):
            output = operation()
        torch.cuda.synchronize()
    finally:
        torch.cuda.nvtx.range_pop()
        if args.nsys_capture:
            torch.cuda.profiler.stop()

    print("NVTX:", range_name)
    print("Output shape:", tuple(output.shape), "valid_length:", valid_length)
    if args.impl == "cuda_baseline":
        print("Expected score grid/block:", (num_rows * valid_length + 7) // 8, 256)
        print("Expected softmax grid/block:", num_rows, 256)
        print("Expected value grid/block:", num_rows, 128)


if __name__ == "__main__":
    main()