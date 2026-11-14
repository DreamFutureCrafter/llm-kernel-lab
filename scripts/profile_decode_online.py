from __future__ import annotations

import argparse

import torch

from benchmarks.bench_decode_online import (
    CASES,
    DTYPES,
    make_online_workload,
)


IMPLEMENTATIONS = [
    "cuda_baseline",
    "online_1",
    "online_4",
    "online_8",
    "torch_sdpa",
]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--impl", choices=IMPLEMENTATIONS, default="online_8"
    )
    parser.add_argument("--case", choices=CASES, default="long")
    parser.add_argument("--dtype", choices=DTYPES, default="fp16")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--nsys-capture", action="store_true")
    args = parser.parse_args()

    if (
        args.warmup < 0
        or args.repeat <= 0
        or not torch.cuda.is_available()
    ):
        parser.error(
            "CUDA, nonnegative warmup and positive repeat are required"
        )

    inputs, operations = make_online_workload(
        args.case, DTYPES[args.dtype]
    )
    operation = operations[args.impl]
    query, _, _, valid_length = inputs

    num_rows = query.size(0) * query.size(2)
    range_name = (
        f"measure_decode_{args.impl}_{args.dtype}_{args.case}"
    )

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
    print("Output shape:", tuple(output.shape))
    print("Valid length:", valid_length)

    if args.impl.startswith("online_"):
        num_splits = int(args.impl.rsplit("_", 1)[1])
        print("Expected partial grid/block:", num_rows * num_splits, 256)

        if num_splits > 1:
            print("Expected merge grid/block:", num_rows, 256)
        else:
            print("Merge kernel: not launched")

    elif args.impl == "cuda_baseline":
        print(
            "Expected score grid/block:",
            (num_rows * valid_length + 7) // 8,
            256,
        )
        print("Expected softmax grid/block:", num_rows, 256)
        print("Expected value grid/block:", num_rows, 128)


if __name__ == "__main__":
    main()