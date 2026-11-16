from __future__ import annotations

import argparse

import torch

from benchmarks.bench_decode_attention import DTYPES
from benchmarks.bench_decode_gqa import CASES, make_gqa_workload


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--case", choices=CASES, default="gqa_mixed")
    parser.add_argument(
        "--impl",
        choices=["direct", "expanded", "day17_mha"],
        default="direct",
    )
    parser.add_argument("--dtype", choices=DTYPES, default="fp16")
    parser.add_argument("--num-splits", type=int, choices=[1, 4, 8], default=4)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--nsys-capture", action="store_true")

    args = parser.parse_args()

    if (
        args.warmup < 0
        or args.repeat <= 0
        or not torch.cuda.is_available()
    ):
        parser.error("CUDA, nonnegative warmup and positive repeat are required")

    inputs, operations = make_gqa_workload(
        args.case, DTYPES[args.dtype], args.num_splits
    )

    if args.impl not in operations:
        parser.error(f"{args.case} supports {list(operations)}")

    operation = operations[args.impl]
    query, _, _, lengths = inputs
    num_rows = query.size(0) * query.size(2)

    range_name = (
        f"measure_day18_{args.case}_{args.impl}_{args.dtype}_s{args.num_splits}"
    )

    for _ in range(args.warmup):
        operation()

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
    print("Output:", tuple(output.shape))
    print("Lengths:", lengths.tolist())
    print("Expected partial grid/block:", num_rows * args.num_splits, 256)

    if args.num_splits > 1:
        print("Expected merge grid/block:", num_rows, 256)


if __name__ == "__main__":
    main()