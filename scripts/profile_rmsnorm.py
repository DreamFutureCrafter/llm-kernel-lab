import argparse

import torch

from llm_kernel_lab import rms_norm_block,rms_norm_warp


DTYPES = {
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument("--impl",choices=["block","warp"],required=True)
    parser.add_argument("--dtype",choices=DTYPES,default="fp32")
    parser.add_argument("--vectorized",action="store_true")
    parser.add_argument("--rows",type=int,default=4096)
    parser.add_argument("--hidden-size",type=int,default=128)
    parser.add_argument("--warmup",type=int,default=10)
    parser.add_argument("--repeat",type=int,default=10)

    args = parser.parse_args()

    if args.rows <= 0 or args.hidden_size <= 0:
        parser.error("rows and hidden size must be positive")
    if args.warmup < 0 or args.repeat <= 0:
        parser.error("invalid warmup/repeat")
    if args.impl == "block" and args.vectorized:
        parser.error("--vectorized is supported only by warp")
    if not torch.cuda.is_available():
        parser.error("CUDA required")
    if (args.dtype == "bf16" and not torch.cuda.is_bf16_supported()):
        parser.error("BF16 unavailable")

    torch.manual_seed(42)

    dtype = DTYPES[args.dtype]

    # 在 CPU 创建随机数据，再传到 GPU，
    # 减少 GPU 随机数初始化 kernel 对采集的干扰。
    input_tensor = torch.randn(args.rows,args.hidden_size).to(device="cuda",dtype=dtype)
    weight = torch.randn(args.hidden_size).to(device="cuda",dtype=dtype)

    access_mode = ( "vectorized" if args.vectorized else "scalar" )
    range_name = (
        f"measure_{args.impl}_{args.dtype}_{access_mode}_"
        f"{args.rows}x{args.hidden_size}"
    )

    vector_eligible = (
        args.hidden_size * input_tensor.element_size() % 16 == 0
        and input_tensor.data_ptr() % 16 == 0
        and weight.data_ptr() % 16 == 0
    )

    def run() -> torch.Tensor:
        if args.impl == "block":
            return rms_norm_block(input_tensor,weight)

        return rms_norm_warp(input_tensor,weight,vectorized=args.vectorized)

    with torch.inference_mode():
        torch.cuda.synchronize()

        for _ in range(args.warmup):
            output_tensor = run()

        torch.cuda.synchronize()
        torch.cuda.nvtx.range_push(range_name)

        try:
            for _ in range(args.repeat):
                output_tensor = run()

            torch.cuda.synchronize()
        finally:
            torch.cuda.nvtx.range_pop()

    print("NVTX 区间：",range_name)
    print("请求向量化：",args.vectorized)
    print("输入满足向量路径条件：",vector_eligible)
    print("输出形状：",tuple(output_tensor.shape))


if __name__ == "__main__":
    main()