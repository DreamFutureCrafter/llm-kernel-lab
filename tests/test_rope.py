import math

import pytest
import torch

from llm_kernel_lab import build_rope_cache
from llm_kernel_lab import rope
from llm_kernel_lab import rope_reference
from llm_kernel_lab.validation import assert_tensors_close


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA required",
)


@pytest.mark.parametrize(
    "shape",
    [
        (1, 1, 1, 2),
        (1, 1, 32, 128),
        (2, 7, 3, 10),
        (2, 17, 5, 96),
        (1, 128, 8, 128),
    ],
)
@pytest.mark.parametrize("start_pos", [0, 37])
def test_matches_reference(shape, start_pos):
    torch.manual_seed(42)

    input_tensor = torch.randn(shape, device="cuda")

    cos_cache, sin_cache = build_rope_cache(
        start_pos + shape[1],
        shape[-1],
    )

    input_before = input_tensor.clone()
    cos_before = cos_cache.clone()
    sin_before = sin_cache.clone()

    actual = rope(
        input_tensor, cos_cache, sin_cache, start_pos
    )
    expected = rope_reference(
        input_tensor, cos_cache, sin_cache, start_pos
    )

    assert_tensors_close(actual, expected)

    for actual_input, expected_input in (
        (input_tensor, input_before),
        (cos_cache, cos_before),
        (sin_cache, sin_before),
    ):
        assert_tensors_close(
            actual_input,
            expected_input,
            rtol=0.0,
            atol=0.0,
        )

    assert actual.data_ptr() != input_tensor.data_ptr()


def test_cache_frequency_values():
    cos_cache, sin_cache = build_rope_cache(
        4,
        4,
        theta=10000.0,
    )

    # D=4 时，两对元素的频率分别为 1 和 0.01。
    expected_cos = torch.tensor(
        [math.cos(3.0), math.cos(0.03)],
        device="cuda",
        dtype=torch.float32,
    )
    expected_sin = torch.tensor(
        [math.sin(3.0), math.sin(0.03)],
        device="cuda",
        dtype=torch.float32,
    )

    assert_tensors_close(cos_cache[3], expected_cos)
    assert_tensors_close(sin_cache[3], expected_sin)


def test_position_zero():
    input_tensor = torch.randn(
        (2, 1, 3, 10),
        device="cuda",
    )
    cos_cache, sin_cache = build_rope_cache(1, 10)

    actual = rope(input_tensor, cos_cache, sin_cache, 0)

    assert_tensors_close(
        actual,
        input_tensor,
        rtol=0.0,
        atol=0.0,
    )


def test_known_rotation():
    input_tensor = torch.tensor(
        [[[[1.0, 2.0, 3.0, 4.0]]]],
        device="cuda",
    )

    # 第一对旋转 90 度，第二对保持不变。
    cos_cache = torch.tensor(
        [[0.0, 1.0]],
        device="cuda",
    )
    sin_cache = torch.tensor(
        [[1.0, 0.0]],
        device="cuda",
    )

    expected = torch.tensor(
        [[[[-2.0, 1.0, 3.0, 4.0]]]],
        device="cuda",
    )

    actual = rope(input_tensor, cos_cache, sin_cache)

    assert_tensors_close(
        actual,
        expected,
        rtol=0.0,
        atol=0.0,
    )


def test_preserves_pair_norm():
    torch.manual_seed(7)

    input_tensor = torch.randn(
        (2, 7, 3, 10),
        device="cuda",
    )
    cos_cache, sin_cache = build_rope_cache(64, 10)

    output_tensor = rope(
        input_tensor,
        cos_cache,
        sin_cache,
        start_pos=29,
    )

    input_pairs = input_tensor.double().reshape(
        2, 7, 3, 5, 2
    )
    output_pairs = output_tensor.double().reshape(
        2, 7, 3, 5, 2
    )

    torch.testing.assert_close(
        output_pairs.square().sum(dim=-1),
        input_pairs.square().sum(dim=-1),
        rtol=1e-5,
        atol=1e-6,
    )


def test_relative_position_dot_product():
    torch.manual_seed(11)

    query = torch.randn((1, 1, 2, 8), device="cuda")
    key = torch.randn_like(query)

    cos_cache, sin_cache = build_rope_cache(16, 8)

    rotated_query = rope(query, cos_cache, sin_cache, 5)
    rotated_key = rope(key, cos_cache, sin_cache, 9)

    relative_key = rope(key, cos_cache, sin_cache, 4)

    left = (
        rotated_query.double() * rotated_key.double()
    ).sum(dim=-1)

    right = (
        query.double() * relative_key.double()
    ).sum(dim=-1)

    torch.testing.assert_close(
        left,
        right,
        rtol=1e-5,
        atol=1e-5,
    )


def test_chunked_positions():
    torch.manual_seed(13)

    input_tensor = torch.randn(
        (2, 11, 3, 10),
        device="cuda",
    )
    cos_cache, sin_cache = build_rope_cache(64, 10)

    full_output = rope(
        input_tensor,
        cos_cache,
        sin_cache,
        start_pos=29,
    )

    first_output = rope(
        input_tensor[:, :5].contiguous(),
        cos_cache,
        sin_cache,
        start_pos=29,
    )
    second_output = rope(
        input_tensor[:, 5:].contiguous(),
        cos_cache,
        sin_cache,
        start_pos=34,
    )

    chunked_output = torch.cat(
        [first_output, second_output],
        dim=1,
    )

    assert_tensors_close(
        chunked_output,
        full_output,
        rtol=0.0,
        atol=0.0,
    )


@pytest.mark.parametrize(
    "shape",
    [(0, 3, 2, 8), (2, 0, 2, 8)],
)
def test_empty_input(shape):
    input_tensor = torch.empty(shape, device="cuda")
    cos_cache, sin_cache = build_rope_cache(8, 8)

    output_tensor = rope(
        input_tensor,
        cos_cache,
        sin_cache,
        start_pos=2,
    )

    assert output_tensor.shape == input_tensor.shape
    assert output_tensor.dtype == torch.float32
    assert output_tensor.device == input_tensor.device
    assert output_tensor.numel() == 0


def test_contiguous_offset_input():
    shape = (2, 3, 4, 8)
    num_elements = 2 * 3 * 4 * 8

    storage = torch.randn(
        num_elements + 1,
        device="cuda",
    )
    input_tensor = storage[1:].view(shape)

    cos_cache, sin_cache = build_rope_cache(16, 8)

    actual = rope(input_tensor, cos_cache, sin_cache, 7)
    expected = rope_reference(
        input_tensor, cos_cache, sin_cache, 7
    )

    assert input_tensor.is_contiguous()
    assert_tensors_close(actual, expected)


def test_current_stream():
    input_tensor = torch.empty(
        (2, 3, 4, 8),
        device="cuda",
    )
    cos_cache, sin_cache = build_rope_cache(16, 8)

    torch.cuda.synchronize()
    stream = torch.cuda.Stream()

    with torch.cuda.stream(stream):
        torch.cuda._sleep(1_000_000)

        input_tensor.normal_()

        actual = rope(
            input_tensor,
            cos_cache,
            sin_cache,
            start_pos=7,
        )
        expected = rope_reference(
            input_tensor,
            cos_cache,
            sin_cache,
            start_pos=7,
        )

    stream.synchronize()

    assert_tensors_close(actual, expected)


@pytest.mark.parametrize(
    "case",
    [
        "input_cpu",
        "input_dtype",
        "input_dim",
        "input_layout",
        "odd_head_dim",
        "zero_heads",
        "cache_cpu",
        "cache_dtype",
        "cache_layout",
        "cache_shape",
        "cache_width",
        "negative_position",
        "position_overflow",
        "requires_grad",
    ],
)
def test_invalid_inputs(case):
    input_tensor = torch.randn(
        (2, 3, 4, 8),
        device="cuda",
    )
    cos_cache, sin_cache = build_rope_cache(16, 8)
    start_pos = 0

    if case == "input_cpu":
        input_tensor = input_tensor.cpu()
    elif case == "input_dtype":
        input_tensor = input_tensor.half()
    elif case == "input_dim":
        input_tensor = input_tensor.view(2, 12, 8)
    elif case == "input_layout":
        input_tensor = torch.randn(
            (2, 3, 8, 4),
            device="cuda",
        ).transpose(-1, -2)
    elif case == "odd_head_dim":
        input_tensor = torch.randn(
            (2, 3, 4, 7),
            device="cuda",
        )
    elif case == "zero_heads":
        input_tensor = torch.empty(
            (2, 3, 0, 8),
            device="cuda",
        )
    elif case == "cache_cpu":
        cos_cache = cos_cache.cpu()
    elif case == "cache_dtype":
        cos_cache = cos_cache.half()
    elif case == "cache_layout":
        cos_cache = torch.ones(
            (4, 16),
            device="cuda",
        ).transpose(0, 1)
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
        rope(
            input_tensor,
            cos_cache,
            sin_cache,
            start_pos,
        )