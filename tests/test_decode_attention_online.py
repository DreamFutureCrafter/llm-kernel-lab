import math

import pytest
import torch

from llm_kernel_lab import (
    decode_attention_online,
    decode_attention_reference,
)
from llm_kernel_lab.validation import assert_tensors_close


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is required"
)

DTYPES = [torch.float32, torch.float16, torch.bfloat16]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "batch_size,num_heads,head_dim,valid_length,capacity,num_splits",
    [
        (1, 1, 7, 1, 3, 1),
        (1, 2, 33, 7, 11, 7),
        (2, 3, 64, 65, 80, 1),
        (2, 3, 129, 257, 300, 4),
        (1, 8, 128, 511, 640, 8),
        (1, 2, 256, 2048, 2050, 8),
    ],
)
def test_reference_and_invalid_suffix(
    dtype,
    batch_size,
    num_heads,
    head_dim,
    valid_length,
    capacity,
    num_splits,
):
    torch.manual_seed(17)

    query = torch.randn(
        (batch_size, 1, num_heads, head_dim),
        device="cuda",
        dtype=dtype,
    )
    key_cache = torch.full(
        (batch_size + 1, capacity, num_heads, head_dim),
        float("nan"),
        device="cuda",
        dtype=dtype,
    )
    value_cache = torch.full_like(key_cache, float("nan"))

    key_cache[:batch_size, :valid_length].normal_()
    value_cache[:batch_size, :valid_length].normal_()

    query_before = query.clone()
    key_before = key_cache.clone()
    value_before = value_cache.clone()

    actual = decode_attention_online(
        query, key_cache, value_cache, valid_length, num_splits
    )
    expected = decode_attention_reference(
        query, key_cache, value_cache, valid_length
    )

    assert torch.isfinite(actual).all().item()
    assert_tensors_close(actual, expected)

    assert actual.data_ptr() != query.data_ptr()
    assert torch.equal(query, query_before)

    torch.testing.assert_close(
        key_cache, key_before, rtol=0, atol=0, equal_nan=True
    )
    torch.testing.assert_close(
        value_cache, value_before, rtol=0, atol=0, equal_nan=True
    )

    if valid_length == 1:
        assert torch.equal(actual, value_cache[:batch_size, :1])


@pytest.mark.parametrize("dtype", DTYPES)
def test_split_counts_agree(dtype):
    torch.manual_seed(18)

    query = torch.randn((2, 1, 3, 128), device="cuda", dtype=dtype)
    key_cache = torch.randn((2, 300, 3, 128), device="cuda", dtype=dtype)
    value_cache = torch.randn_like(key_cache)
    valid_length = 257

    expected = decode_attention_reference(
        query, key_cache, value_cache, valid_length
    )

    for num_splits in [1, 2, 4, 8, 32]:
        actual = decode_attention_online(
            query, key_cache, value_cache, valid_length, num_splits
        )
        assert_tensors_close(actual, expected)


@pytest.mark.parametrize("num_splits", [1, 4, 8])
def test_uniform_attention_with_unequal_segments(num_splits):
    # 67 不能被 4 或 8 整除，可以检查不同长度分段的合并。
    query = torch.zeros((2, 1, 3, 33), device="cuda")
    key_cache = torch.randn((2, 80, 3, 33), device="cuda")
    value_cache = torch.randn_like(key_cache)

    actual = decode_attention_online(
        query, key_cache, value_cache, 67, num_splits
    )
    expected = value_cache[:, :67].mean(dim=1, keepdim=True)

    assert_tensors_close(actual, expected)


@pytest.mark.parametrize("num_splits", [1, 3, 32])
def test_large_maximum_changes_across_tiles_and_splits(num_splits):
    # 后面的 tile / split 出现很大的新最大值。
    # 如果旧 u 和 l 没有正确重缩放，这个测试会失败。
    query = torch.ones((1, 1, 1, 1), device="cuda")

    key_cache = torch.full((1, 129, 1, 1), -1000.0, device="cuda")
    value_cache = torch.zeros_like(key_cache)

    key_cache[0, 64, 0, 0] = 1000.0
    key_cache[0, 128, 0, 0] = 999.0

    value_cache[0, 64, 0, 0] = 3.0
    value_cache[0, 128, 0, 0] = 9.0

    expected_value = (3.0 + 9.0 * math.exp(-1.0)) / (1.0 + math.exp(-1.0))

    actual = decode_attention_online(
        query, key_cache, value_cache, 129, num_splits
    )

    assert torch.isfinite(actual).all().item()
    assert_tensors_close(
        actual, torch.full_like(query, expected_value)
    )


def test_contiguous_storage_offset():
    def make_offset_tensor(shape):
        storage = torch.randn(math.prod(shape) + 1, device="cuda")
        return storage[1:].view(shape)

    query = make_offset_tensor((2, 1, 3, 33))
    key_cache = make_offset_tensor((2, 19, 3, 33))
    value_cache = make_offset_tensor((2, 19, 3, 33))

    actual = decode_attention_online(
        query, key_cache, value_cache, 17, 4
    )
    expected = decode_attention_reference(
        query, key_cache, value_cache, 17
    )

    assert_tensors_close(actual, expected)


@pytest.mark.parametrize("num_splits", [1, 4])
def test_current_stream(num_splits):
    query = torch.zeros((2, 1, 2, 33), device="cuda")
    key_cache = torch.zeros((2, 65, 2, 33), device="cuda")
    value_cache = torch.zeros_like(key_cache)

    torch.cuda.synchronize()
    stream = torch.cuda.Stream()

    with torch.cuda.stream(stream):
        torch.cuda._sleep(1_000_000)
        value_cache.fill_(7.0)

        output = decode_attention_online(
            query, key_cache, value_cache, 65, num_splits
        )
        observed = output.clone()

    stream.synchronize()
    assert_tensors_close(observed, torch.full_like(observed, 7.0))


def test_empty_batch():
    query = torch.empty((0, 1, 2, 8), device="cuda")
    cache = torch.empty((1, 8, 2, 8), device="cuda")

    output = decode_attention_online(query, cache, cache, 8, 4)

    assert output.shape == query.shape
    assert output.dtype == query.dtype
    assert output.device == query.device


@pytest.mark.parametrize(
    "case",
    [
        "zero_length",
        "overflow",
        "zero_splits",
        "too_many_splits",
        "splits_exceed_length",
        "head_dim_limit",
        "gqa",
        "multi_query",
        "batch",
        "value_shape",
        "dtype",
        "layout",
        "cpu",
        "grad",
    ],
)
def test_invalid_inputs(case):
    query = torch.randn((2, 1, 4, 8), device="cuda")
    key_cache = torch.randn((2, 8, 4, 8), device="cuda")
    value_cache = torch.randn_like(key_cache)

    valid_length = 5
    num_splits = 1

    if case == "zero_length":
        valid_length = 0
    elif case == "overflow":
        valid_length = 9
    elif case == "zero_splits":
        num_splits = 0
    elif case == "too_many_splits":
        num_splits = 33
    elif case == "splits_exceed_length":
        num_splits = 6
    elif case == "head_dim_limit":
        query = torch.randn((2, 1, 4, 257), device="cuda")
        key_cache = torch.randn((2, 8, 4, 257), device="cuda")
        value_cache = torch.randn_like(key_cache)
    elif case == "gqa":
        query = torch.randn((2, 1, 8, 8), device="cuda")
    elif case == "multi_query":
        query = torch.randn((2, 2, 4, 8), device="cuda")
    elif case == "batch":
        key_cache = key_cache[:1]
        value_cache = value_cache[:1]
    elif case == "value_shape":
        value_cache = value_cache[:1]
    elif case == "dtype":
        value_cache = value_cache.half()
    elif case == "layout":
        key_cache = key_cache.transpose(1, 3)
    elif case == "cpu":
        query = query.cpu()
    elif case == "grad":
        query.requires_grad_()

    with pytest.raises(RuntimeError):
        decode_attention_online(
            query, key_cache, value_cache, valid_length, num_splits
        )


@pytest.mark.parametrize(
    "valid_length,num_splits",
    [(True, 1), (4.0, 1), (4, True), (4, 2.0)],
)
def test_integer_parameters(valid_length, num_splits):
    query = torch.zeros((1, 1, 1, 8), device="cuda")
    cache = torch.zeros((1, 8, 1, 8), device="cuda")

    with pytest.raises(TypeError):
        decode_attention_online(
            query, cache, cache, valid_length, num_splits
        )