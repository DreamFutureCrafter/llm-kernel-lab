import math

import pytest
import torch

from llm_kernel_lab import build_rope_cache, rope_optimized, rope_reference
from llm_kernel_lab.validation import assert_tensors_close


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is required"
)

DTYPES = [torch.float32, torch.float16, torch.bfloat16]


def reference_output(input_tensor, cos_cache, sin_cache, start_pos):
    return rope_reference(
        input_tensor.float(), cos_cache, sin_cache, start_pos
    ).to(input_tensor.dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("vectorized", [False, True])
@pytest.mark.parametrize(
    "shape",
    [
        (1, 1, 1, 2),
        (1, 1, 32, 128),
        (2, 7, 3, 10),
        (2, 17, 5, 96),
        (1, 19, 8, 128),
    ],
)
def test_matches_reference(dtype, vectorized, shape):
    torch.manual_seed(42)
    input_tensor = torch.randn(shape).to(device="cuda", dtype=dtype)
    start_pos = 37
    cos_cache, sin_cache = build_rope_cache(start_pos + shape[1], shape[-1])

    input_before = input_tensor.clone()
    cos_before = cos_cache.clone()
    sin_before = sin_cache.clone()

    actual = rope_optimized(
        input_tensor, cos_cache, sin_cache, start_pos, vectorized=vectorized
    )
    expected = reference_output(input_tensor, cos_cache, sin_cache, start_pos)

    assert_tensors_close(actual, expected)
    assert_tensors_close(input_tensor, input_before, rtol=0, atol=0)
    assert_tensors_close(cos_cache, cos_before, rtol=0, atol=0)
    assert_tensors_close(sin_cache, sin_before, rtol=0, atol=0)
    assert actual.data_ptr() != input_tensor.data_ptr()


@pytest.mark.parametrize("dtype", DTYPES)
def test_unaligned_input_falls_back(dtype):
    shape = (2, 7, 3, 128)
    storage = torch.randn(math.prod(shape) + 1, device="cuda", dtype=dtype)
    input_tensor = storage[1:].view(shape)
    cos_cache, sin_cache = build_rope_cache(64, 128)

    assert input_tensor.is_contiguous()
    assert input_tensor.data_ptr() % 16 != 0

    actual = rope_optimized(
        input_tensor, cos_cache, sin_cache, 37, vectorized=True
    )
    expected = reference_output(input_tensor, cos_cache, sin_cache, 37)
    assert_tensors_close(actual, expected)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("vectorized", [False, True])
def test_different_qk_heads(dtype, vectorized):
    torch.manual_seed(7)
    query = torch.randn((2, 7, 32, 128), device="cuda", dtype=dtype)
    key = torch.randn((2, 7, 8, 128), device="cuda", dtype=dtype)
    cos_cache, sin_cache = build_rope_cache(64, 128)

    for input_tensor in (query, key):
        actual = rope_optimized(
            input_tensor, cos_cache, sin_cache, 37, vectorized=vectorized
        )
        expected = reference_output(input_tensor, cos_cache, sin_cache, 37)
        assert_tensors_close(actual, expected)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("vectorized", [False, True])
def test_chunked_positions(dtype, vectorized):
    input_tensor = torch.randn((2, 11, 3, 128), device="cuda", dtype=dtype)
    cos_cache, sin_cache = build_rope_cache(64, 128)

    full_output = rope_optimized(
        input_tensor, cos_cache, sin_cache, 29, vectorized=vectorized
    )
    first_output = rope_optimized(
        input_tensor[:, :5].contiguous(), cos_cache, sin_cache, 29,
        vectorized=vectorized,
    )
    second_output = rope_optimized(
        input_tensor[:, 5:].contiguous(), cos_cache, sin_cache, 34,
        vectorized=vectorized,
    )

    assert_tensors_close(
        torch.cat([first_output, second_output], dim=1),
        full_output,
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("shape", [(0, 3, 2, 128), (2, 0, 2, 128)])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("vectorized", [False, True])
def test_empty_input(shape, dtype, vectorized):
    input_tensor = torch.empty(shape, device="cuda", dtype=dtype)
    cos_cache, sin_cache = build_rope_cache(16, 128)

    actual = rope_optimized(
        input_tensor, cos_cache, sin_cache, 2, vectorized=vectorized
    )
    assert actual.shape == input_tensor.shape
    assert actual.dtype == dtype
    assert actual.device == input_tensor.device
    assert actual.numel() == 0


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("vectorized", [False, True])
def test_current_stream(dtype, vectorized):
    input_tensor = torch.empty((2, 7, 3, 128), device="cuda", dtype=dtype)
    cos_cache, sin_cache = build_rope_cache(64, 128)
    torch.cuda.synchronize()
    stream = torch.cuda.Stream()

    with torch.cuda.stream(stream):
        torch.cuda._sleep(1_000_000)
        input_tensor.normal_()
        actual = rope_optimized(
            input_tensor, cos_cache, sin_cache, 37, vectorized=vectorized
        )
        expected = reference_output(input_tensor, cos_cache, sin_cache, 37)

    stream.synchronize()
    assert_tensors_close(actual, expected)


@pytest.mark.parametrize(
    "case",
    [
        "input_cpu", "input_dtype", "input_dim", "input_layout",
        "odd_head_dim", "zero_heads", "cache_cpu", "cache_dtype",
        "cache_layout", "cache_shape", "cache_width",
        "negative_position", "position_overflow", "requires_grad",
    ],
)
def test_invalid_inputs(case):
    input_tensor = torch.randn((2, 3, 4, 8), device="cuda")
    cos_cache, sin_cache = build_rope_cache(16, 8)
    start_pos = 0

    if case == "input_cpu":
        input_tensor = input_tensor.cpu()
    elif case == "input_dtype":
        input_tensor = input_tensor.double()
    elif case == "input_dim":
        input_tensor = input_tensor.view(2, 12, 8)
    elif case == "input_layout":
        input_tensor = torch.randn((2, 3, 8, 4), device="cuda").transpose(-1, -2)
    elif case == "odd_head_dim":
        input_tensor = torch.randn((2, 3, 4, 7), device="cuda")
    elif case == "zero_heads":
        input_tensor = torch.empty((2, 3, 0, 8), device="cuda")
    elif case == "cache_cpu":
        cos_cache = cos_cache.cpu()
    elif case == "cache_dtype":
        cos_cache = cos_cache.half()
    elif case == "cache_layout":
        cos_cache = torch.ones((4, 16), device="cuda").transpose(0, 1)
    elif case == "cache_shape":
        sin_cache = sin_cache[:-1].contiguous()
    elif case == "cache_width":
        cos_cache, sin_cache = build_rope_cache(16, 10)
    elif case == "negative_position":
        start_pos = -1
    elif case == "position_overflow":
        start_pos = 14
    elif case == "requires_grad":
        input_tensor.requires_grad_()

    with pytest.raises(RuntimeError):
        rope_optimized(
            input_tensor, cos_cache, sin_cache, start_pos, vectorized=True
        )