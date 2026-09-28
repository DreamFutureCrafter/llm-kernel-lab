from __future__ import annotations

import argparse

import torch

from llm_kernel_lab import rms_norm_block
from llm_kernel_lab import rms_norm_warp


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--impl",
        choices=[
            "block",
            "warp",
        ],
        required=True,
    )

    parser.add_argument(
        "--rows",
        type=int,
        default=4096,
    )

    parser.add_argument(
        "--hidden-size",
        type=int,
        default=128,
    )

    parser.add_argument(
        "--warmup",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--repeat",
        type=int,
        default=10,
    )

    args = parser.parse_args()
    if args.rows <= 0:
        parser.error("--rows must be positive")

    if args.hidden_size <= 0:
        parser.error("--hidden-size must be positive")

    if args.warmup < 0:
        parser.error("--warmup must not be negative")

    if args.repeat <= 0:
        parser.error("--repeat must be positive")

    torch.manual_seed(42)

    # 先在 CPU 生成，再复制到 GPU，
    # 避免输入生成阶段混入额外的 GPU Kernel。
    input_cpu = torch.randn((args.rows, args.hidden_size),dtype=torch.float32)
    weight_cpu = torch.randn(args.hidden_size,dtype=torch.float32)

    input_tensor = input_cpu.to(device="cuda")
    weight = weight_cpu.to(device="cuda")

    implementation = (
        rms_norm_block
        if args.impl == "block"
        else rms_norm_warp
    )

    torch.cuda.synchronize()

    with torch.inference_mode():        #避免出现 autograd 相关的 kernel
        for _ in range(args.warmup):
            output = implementation(input_tensor, weight)
        torch.cuda.synchronize()

        range_name = (f"measure_{args.impl}_"f"{args.rows}x{args.hidden_size}")

        torch.cuda.nvtx.range_push(range_name)

        for _ in range(args.repeat):
            output = implementation(input_tensor, weight)

        torch.cuda.synchronize()

        torch.cuda.nvtx.range_pop()

    print(
        f"impl={args.impl}, "
        f"shape={tuple(output.shape)}, "
        f"warmup={args.warmup}, "
        f"repeat={args.repeat}"
    )


if __name__ == "__main__":
    main()