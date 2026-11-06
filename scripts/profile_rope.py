import argparse

import torch

from llm_kernel_lab import build_rope_cache
from llm_kernel_lab import rope
from llm_kernel_lab import rope_reference


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--impl",
        choices=["torch", "cuda"],
        default="cuda",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--sequence-length", type=int, default=512)
    parser.add_argument("--num-heads", type=int, default=32)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--start-pos", type=int, default=37)
    parser.add_argument("--theta", type=float, default=500000.0)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeat", type=int, default=10)

    args = parser.parse_args()

    if min(
        args.batch_size,
        args.sequence_length,
        args.num_heads,
        args.head_dim,
    ) <= 0:
        parser.error("all shape dimensions must be positive")

    if args.head_dim % 2 != 0:
        parser.error("head-dim must be even")

    if args.start_pos < 0:
        parser.error("start-pos must be nonnegative")

    if args.warmup < 0 or args.repeat <= 0:
        parser.error("invalid warmup/repeat")

    if not torch.cuda.is_available():
        parser.error("CUDA required")

    torch.manual_seed(42)

    shape = (
        args.batch_size,
        args.sequence_length,
        args.num_heads,
        args.head_dim,
    )

    input_tensor = torch.randn(shape).to("cuda")

    cos_cache, sin_cache = build_rope_cache(
        args.start_pos + args.sequence_length,
        args.head_dim,
        theta=args.theta,
    )

    implementation = (
        rope if args.impl == "cuda" else rope_reference
    )

    range_name = (
        f"measure_rope_{args.impl}_"
        f"{args.batch_size}x{args.sequence_length}x"
        f"{args.num_heads}x{args.head_dim}"
    )

    with torch.inference_mode():
        for _ in range(args.warmup):
            output_tensor = implementation(
                input_tensor,
                cos_cache,
                sin_cache,
                args.start_pos,
            )

        torch.cuda.synchronize()
        torch.cuda.nvtx.range_push(range_name)

        try:
            for _ in range(args.repeat):
                output_tensor = implementation(
                    input_tensor,
                    cos_cache,
                    sin_cache,
                    args.start_pos,
                )

            torch.cuda.synchronize()
        finally:
            torch.cuda.nvtx.range_pop()

    print("NVTX:", range_name)
    print("Implementation:", args.impl)
    print("Input shape:", tuple(input_tensor.shape))
    print("Output shape:", tuple(output_tensor.shape))
    print("start_pos:", args.start_pos)
    print("theta:", args.theta)


if __name__ == "__main__":
    main()