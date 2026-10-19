import argparse

import torch

from llm_kernel_lab import fused_add_rms_norm
from llm_kernel_lab import fused_add_rms_norm_triton
from llm_kernel_lab import rms_norm_triton
from llm_kernel_lab import rms_norm_warp


DTYPES = {
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--operator",
        choices=["rmsnorm", "fused"],
        default="fused",
    )
    parser.add_argument(
        "--impl",
        choices=["cuda", "triton"],
        required=True,
    )
    parser.add_argument("--dtype", choices=DTYPES, default="fp16")
    parser.add_argument("--rows", type=int, default=4096)
    parser.add_argument("--hidden-size", type=int, default=1024)
    parser.add_argument(
        "--num-warps",
        type=int,
        choices=[1, 2, 4, 8],
        default=4,
    )
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeat", type=int, default=10)

    args = parser.parse_args()

    if args.rows <= 0 or args.hidden_size <= 0:
        parser.error("rows and hidden-size must be positive")

    if args.warmup < 0 or args.repeat <= 0:
        parser.error("invalid warmup/repeat")

    if not torch.cuda.is_available():
        parser.error("CUDA required")

    if args.dtype == "bf16" and not torch.cuda.is_bf16_supported():
        parser.error("BF16 unavailable")

    torch.manual_seed(42)

    dtype = DTYPES[args.dtype]
    shape = (args.rows, args.hidden_size)

    input_tensor = torch.randn(shape).to(
        device="cuda",
        dtype=dtype,
    )
    residual = torch.randn(shape).to(
        device="cuda",
        dtype=dtype,
    )
    weight = torch.randn(args.hidden_size).to(
        device="cuda",
        dtype=dtype,
    )

    def run():
        if args.operator == "rmsnorm":
            if args.impl == "cuda":
                return rms_norm_warp(
                    input_tensor,
                    weight,
                    vectorized=True,
                )

            return rms_norm_triton(
                input_tensor,
                weight,
                num_warps=args.num_warps,
            )

        if args.impl == "cuda":
            # 融合 CUDA 对照固定使用 Day 10 的 reread 版本。
            return fused_add_rms_norm(
                input_tensor,
                residual,
                weight,
                cache_values=False,
            )

        return fused_add_rms_norm_triton(
            input_tensor,
            residual,
            weight,
            num_warps=args.num_warps,
        )

    implementation_name = (
        f"triton_w{args.num_warps}"
        if args.impl == "triton"
        else "cuda"
    )

    range_name = (
        f"measure_day11_{args.operator}_"
        f"{implementation_name}_{args.dtype}_"
        f"{args.rows}x{args.hidden_size}"
    )

    with torch.inference_mode():
        for _ in range(args.warmup):
            outputs = run()

        torch.cuda.synchronize()

        torch.cuda.nvtx.range_push(range_name)

        try:
            for _ in range(args.repeat):
                outputs = run()

            torch.cuda.synchronize()
        finally:
            torch.cuda.nvtx.range_pop()

    print("NVTX:", range_name)
    print("Operator:", args.operator)
    print("Implementation:", implementation_name)
    print("Input shape:", tuple(input_tensor.shape))

    if isinstance(outputs, tuple):
        output_tensor, residual_output = outputs
        print("output_tensor:", tuple(output_tensor.shape))
        print("residual_output:", tuple(residual_output.shape))
    else:
        print("output_tensor:", tuple(outputs.shape))


if __name__ == "__main__":
    main()