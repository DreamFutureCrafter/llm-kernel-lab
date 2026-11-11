import math

import pytest
import torch

from llm_kernel_lab import (
    build_rope_cache,
    decode_attention_baseline,
    decode_attention_reference,
    fused_rope_kv_cache_append_,
    rope_optimized,
    rope_reference,
)
from llm_kernel_lab.validation import assert_tensors_close


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is required"
)
DTYPES = [torch.float32, torch.float16, torch.bfloat16]


def test_known_weights():
    query = torch.tensor([[[[1., 0.]]]], device="cuda")
    key_cache = torch.tensor(
        [[[[0., 0.]], [[math.sqrt(2) * math.log(3), 0.]]]], device="cuda"
    )
    value_cache = torch.tensor([[[[4., 0.]], [[0., 8.]]]], device="cuda")
    expected = torch.tensor([[[[1., 6.]]]], device="cuda")

    actual = decode_attention_baseline(query, key_cache, value_cache, 2)
    assert_tensors_close(actual, expected)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "batch_size,num_heads,head_dim,valid_length,capacity",
    [
        (1, 1, 7, 1, 7),
        (2, 3, 33, 7, 11),
        (2, 3, 129, 17, 19),
        (1, 8, 128, 257, 257),
        (2, 4, 64, 511, 640),
    ],
)
def test_prefix_and_reference(dtype, batch_size, num_heads, head_dim,
                              valid_length, capacity):
    torch.manual_seed(16)
    query = torch.randn((batch_size, 1, num_heads, head_dim), device="cuda", dtype=dtype)
    cache_shape = (batch_size + 1, capacity, num_heads, head_dim)
    key_cache = torch.full(cache_shape, float("nan"), device="cuda", dtype=dtype)
    value_cache = torch.full_like(key_cache, float("nan"))

    # 未使用的最后一个 batch 和每个 batch 的无效后缀保留 NaN。
    key_cache[:batch_size, :valid_length].normal_()
    value_cache[:batch_size, :valid_length].normal_()
    query_before = query.clone()
    key_before = key_cache.clone()
    value_before = value_cache.clone()

    actual = decode_attention_baseline(query, key_cache, value_cache, valid_length)
    expected = decode_attention_reference(query, key_cache, value_cache, valid_length)

    assert torch.isfinite(actual).all().item()
    assert_tensors_close(actual, expected)
    assert actual.data_ptr() != query.data_ptr()
    assert torch.equal(query, query_before)
    torch.testing.assert_close(key_cache, key_before, rtol=0, atol=0, equal_nan=True)
    torch.testing.assert_close(value_cache, value_before, rtol=0, atol=0, equal_nan=True)

    if valid_length == 1:
        assert torch.equal(actual, value_cache[:batch_size, :1])


def test_uniform_attention():
    # Q 全零 => 全部分数相同 => 输出是有效 V 的均值。
    query = torch.zeros((2, 1, 3, 8), device="cuda")
    key_cache = torch.randn((2, 11, 3, 8), device="cuda")
    value_cache = torch.randn_like(key_cache)
    actual = decode_attention_baseline(query, key_cache, value_cache, 7)
    assert_tensors_close(actual, value_cache[:, :7].mean(dim=1, keepdim=True))


def test_large_scores_are_stable():
    query = torch.tensor([[[[100.]]]], device="cuda")
    key_cache = torch.tensor([[[[1.]], [[2.]]]], device="cuda")
    value_cache = torch.tensor([[[[3.]], [[7.]]]], device="cuda")
    actual = decode_attention_baseline(query, key_cache, value_cache, 2)
    assert_tensors_close(actual, torch.full_like(query, 7.0))


def test_contiguous_storage_offset():
    def offset_tensor(shape):
        storage = torch.randn(math.prod(shape) + 1, device="cuda")
        return storage[1:].view(shape)

    query = offset_tensor((2, 1, 3, 33))
    key_cache = offset_tensor((2, 9, 3, 33))
    value_cache = offset_tensor((2, 9, 3, 33))
    actual = decode_attention_baseline(query, key_cache, value_cache, 7)
    assert_tensors_close(
        actual, decode_attention_reference(query, key_cache, value_cache, 7)
    )


def test_day15_write_then_day16_read():
    torch.manual_seed(21)
    dtype = torch.float16
    raw_keys = torch.randn((2, 6, 8, 128), device="cuda", dtype=dtype)
    raw_values = torch.randn_like(raw_keys)
    raw_query = torch.randn((2, 1, 8, 128), device="cuda", dtype=dtype)
    key_cache = torch.full((2, 10, 8, 128), float("nan"), device="cuda", dtype=dtype)
    value_cache = torch.full_like(key_cache, float("nan"))
    cos_cache, sin_cache = build_rope_cache(10, 128)

    for begin, end in [(0, 5), (5, 6)]:
        fused_rope_kv_cache_append_(
            raw_keys[:, begin:end].contiguous(),
            raw_values[:, begin:end].contiguous(),
            key_cache, value_cache, cos_cache, sin_cache, begin,
        )

    rotated_query = rope_optimized(raw_query, cos_cache, sin_cache, 5)
    actual = decode_attention_baseline(rotated_query, key_cache, value_cache, 6)

    # 独立构造参考 K/Q，避免两条链同时依赖同一份 CUDA 旋转结果。
    expected_keys = rope_reference(raw_keys.float(), cos_cache, sin_cache, 0).to(dtype)
    expected_query = rope_reference(raw_query.float(), cos_cache, sin_cache, 5).to(dtype)
    expected = decode_attention_reference(expected_query, expected_keys, raw_values, 6)
    assert_tensors_close(actual, expected)


def test_current_stream():
    query = torch.zeros((2, 1, 2, 8), device="cuda")
    key_cache = torch.zeros((2, 8, 2, 8), device="cuda")
    value_cache = torch.zeros_like(key_cache)
    torch.cuda.synchronize()

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        torch.cuda._sleep(1_000_000)
        value_cache.fill_(7)
        output = decode_attention_baseline(query, key_cache, value_cache, 4)
        observed = output.clone()

    stream.synchronize()
    assert torch.equal(observed, torch.full_like(observed, 7))


def test_empty_batch():
    query = torch.empty((0, 1, 2, 8), device="cuda")
    cache = torch.empty((1, 4, 2, 8), device="cuda")
    output = decode_attention_baseline(query, cache, cache, 1)
    assert output.shape == query.shape
    assert output.dtype == query.dtype and output.device == query.device


@pytest.mark.parametrize(
    "case",
    [
        "zero_length", "overflow", "multi_query", "batch", "gqa",
        "head_dim", "value_shape", "dtype", "double", "layout", "cpu", "grad",
    ],
)
def test_invalid_inputs(case):
    query = torch.randn((2, 1, 4, 8), device="cuda")
    key_cache = torch.randn((2, 8, 4, 8), device="cuda")
    value_cache = torch.randn_like(key_cache)
    valid_length = 5

    if case == "zero_length":
        valid_length = 0
    elif case == "overflow":
        valid_length = 9
    elif case == "multi_query":
        query = torch.randn((2, 2, 4, 8), device="cuda")
    elif case == "batch":
        key_cache, value_cache = key_cache[:1], value_cache[:1]
    elif case == "gqa":
        query = torch.randn((2, 1, 8, 8), device="cuda")
    elif case == "head_dim":
        query = torch.randn((2, 1, 4, 7), device="cuda")
    elif case == "value_shape":
        value_cache = value_cache[:1]
    elif case == "dtype":
        value_cache = value_cache.half()
    elif case == "double":
        query, key_cache, value_cache = query.double(), key_cache.double(), value_cache.double()
    elif case == "layout":
        key_cache = key_cache.transpose(1, 3)
    elif case == "cpu":
        query = query.cpu()
    elif case == "grad":
        query.requires_grad_()

    with pytest.raises(RuntimeError):
        decode_attention_baseline(query, key_cache, value_cache, valid_length)