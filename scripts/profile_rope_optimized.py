from __future__ import annotations

import argparse

import torch

from llm_kernel_lab import build_rope_cache, rope_optimized


DTYPES = {
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--impl", choices=["scalar", "vector"], default="scalar")
    parser.add_argument("--dtype", choices=DTYPES, default="fp16")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--sequence-length", type=int, default=512)
    parser.add_argument("--num-heads", type=int, default=32)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--start-pos", type=int, default=37)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()

    shape = (
        args.batch_size, args.sequence_length, args.num_heads, args.head_dim
    )
    if any(value <= 0 for value in shape) or args.head_dim % 2:
        parser.error("positive dimensions and an even head-dim are required")
    if args.start_pos < 0 or args.warmup < 0 or args.repeat <= 0:
        parser.error("invalid start-pos, warmup or repeat")
    if not torch.cuda.is_available():
        parser.error("CUDA is required")

    torch.manual_seed(42)
    input_tensor = torch.randn(shape).to(device="cuda", dtype=DTYPES[args.dtype])
    cos_cache, sin_cache = build_rope_cache(
        args.start_pos + args.sequence_length, args.head_dim
    )
    vectorized = args.impl == "vector"
    elements_per_pack = 16 // input_tensor.element_size()
    width_supports_pack = args.head_dim % elements_per_pack == 0
    elements_per_thread = elements_per_pack if width_supports_pack else 2
    num_groups = input_tensor.numel() // elements_per_thread
    predicted_grid = (num_groups + 255) // 256
    range_name = (
        f"measure_rope_{args.impl}_{args.dtype}_" + "x".join(map(str, shape))
    )

    with torch.inference_mode():
        for _ in range(args.warmup):
            output_tensor = rope_optimized(
                input_tensor, cos_cache, sin_cache, args.start_pos,
                vectorized=vectorized,
            )
        torch.cuda.synchronize()

        torch.cuda.nvtx.range_push(range_name)
        try:
            for _ in range(args.repeat):
                output_tensor = rope_optimized(
                    input_tensor, cos_cache, sin_cache, args.start_pos,
                    vectorized=vectorized,
                )
            torch.cuda.synchronize()
        finally:
            torch.cuda.nvtx.range_pop()

    print("NVTX:", range_name)
    print("Shape:", tuple(output_tensor.shape), "dtype:", output_tensor.dtype)
    print("Requested vectorized:", vectorized)
    print("Width supports pack:", width_supports_pack)
    print("Input pointer mod 16:", input_tensor.data_ptr() % 16)
    print("Output pointer mod 16:", output_tensor.data_ptr() % 16)
    print("Elements per thread:", elements_per_thread)
    print("Predicted grid:", predicted_grid, "block:", 256)


if __name__ == "__main__":
    main()