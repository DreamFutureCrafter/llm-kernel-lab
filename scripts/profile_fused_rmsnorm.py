import argparse
import torch
from llm_kernel_lab import add_rms_norm_unfused, fused_add_rms_norm

DTYPES = {
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--impl",
        choices=[
            "unfused_scalar",
            "unfused_vec",
            "fused_reread",
            "fused_cache",
        ],
        required=True,
    )
    parser.add_argument("--dtype",choices=DTYPES,default="fp16")
    parser.add_argument("--rows",type=int,default=4096)
    parser.add_argument("--hidden-size",type=int,default=1024)
    parser.add_argument("--warmup",type=int,default=20)
    parser.add_argument("--repeat",type=int,default=10)

    args = parser.parse_args()

    if args.rows <= 0 or args.hidden_size <= 0:
        parser.error("rows and hidden size must be positive")
    if args.warmup < 0 or args.repeat <= 0:
        parser.error("invalid warmup/repeat")
    if not torch.cuda.is_available():
        parser.error("CUDA required")
    if (args.dtype == "bf16" and not torch.cuda.is_bf16_supported()):
        parser.error("BF16 unavailable")

    torch.manual_seed(42)

    dtype = DTYPES[args.dtype]
    shape = (args.rows, args.hidden_size)

    input_tensor = torch.randn(shape).to(device="cuda",dtype=dtype)
    residual = torch.randn(shape).to(device="cuda",dtype=dtype)
    weight = torch.randn(args.hidden_size).to(device="cuda",dtype=dtype)

    def run():
        if args.impl == "unfused_scalar":
            return add_rms_norm_unfused(
                input_tensor, residual, weight, vectorized=False,
            )

        if args.impl == "unfused_vec":
            return add_rms_norm_unfused(
                input_tensor, residual, weight, vectorized=True,
            )

        return fused_add_rms_norm(
            input_tensor,
            residual,
            weight,
            cache_values=(args.impl == "fused_cache"),
        )

    range_name = (
        f"measure_{args.impl}_{args.dtype}_"
        f"{args.rows}x{args.hidden_size}"
    )

    with torch.inference_mode():
        torch.cuda.synchronize()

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

    output_tensor, residual_output = outputs

    print("NVTX:",range_name)
    print("实现：",args.impl)
    print("缓存行宽条件：",args.hidden_size <= 1024)
    print("output_tensor:",tuple(output_tensor.shape))
    print("residual_output:",tuple(residual_output.shape))


if __name__ == "__main__":
    main()