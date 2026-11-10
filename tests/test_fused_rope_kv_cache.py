import math

import pytest
import torch

from llm_kernel_lab import (
    build_rope_cache, fused_rope_kv_cache_append_, rope_reference,
)
from llm_kernel_lab.validation import assert_tensors_close


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is required"
)
DTYPES = [torch.float32, torch.float16, torch.bfloat16]


def bit_view(tensor):
    integer_dtype = torch.int32 if tensor.element_size() == 4 else torch.int16
    return tensor.contiguous().view(integer_dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "shape,capacity,start_pos",
    [
        ((1, 1, 8, 128), 8, 0),
        ((2, 3, 8, 128), 16, 7),
        ((2, 7, 3, 10), 11, 4),   # 非整组宽度，正好写到末尾
        ((4, 1, 8, 128), 64, 63),
    ],
)
def test_matches_reference(dtype, shape, capacity, start_pos):
    torch.manual_seed(42)
    batch_size, sequence_length, num_kv_heads, head_dim = shape
    key = torch.randn(shape, device="cuda", dtype=dtype)
    value = torch.randn_like(key)
    cache_shape = (batch_size + 1, capacity, num_kv_heads, head_dim)
    key_cache = torch.full(cache_shape, -17, device="cuda", dtype=dtype)
    value_cache = torch.full_like(key_cache, 23)
    end_pos = start_pos + sequence_length
    cos_cache, sin_cache = build_rope_cache(end_pos, head_dim)

    expected = rope_reference(key.float(), cos_cache, sin_cache, start_pos).to(dtype)
    expected_value_cache = value_cache.clone()
    expected_value_cache[:batch_size, start_pos:end_pos].copy_(value)

    originals = [t.clone() for t in (key, value, cos_cache, sin_cache)]
    versions = (key_cache._version, value_cache._version)
    pointers = (key_cache.data_ptr(), value_cache.data_ptr())

    result = fused_rope_kv_cache_append_(
        key, value, key_cache, value_cache, cos_cache, sin_cache, start_pos
    )

    assert result is None
    assert pointers == (key_cache.data_ptr(), value_cache.data_ptr())
    assert key_cache._version > versions[0] and value_cache._version > versions[1]
    assert_tensors_close(key_cache[:batch_size, start_pos:end_pos], expected)
    assert torch.equal(bit_view(value_cache), bit_view(expected_value_cache))

    assert (key_cache[:batch_size, :start_pos] == -17).all().item()
    assert (key_cache[:batch_size, end_pos:] == -17).all().item()
    assert (key_cache[batch_size:] == -17).all().item()

    for tensor, before in zip((key, value, cos_cache, sin_cache), originals):
        assert torch.equal(tensor, before)


def test_prefill_then_decode_preserves_history():
    torch.manual_seed(15)
    key = torch.randn((2, 6, 8, 128), device="cuda", dtype=torch.float16)
    value = torch.randn_like(key)
    key_cache = torch.full((2, 10, 8, 128), -17, device="cuda", dtype=key.dtype)
    value_cache = torch.full_like(key_cache, 23)
    cos_cache, sin_cache = build_rope_cache(10, 128)

    def append(begin, end):
        fused_rope_kv_cache_append_(
            key[:, begin:end].contiguous(), value[:, begin:end].contiguous(),
            key_cache, value_cache, cos_cache, sin_cache, begin,
        )

    append(0, 5)
    history_key = key_cache[:, :5].clone()
    history_value = value_cache[:, :5].clone()
    append(5, 6)

    expected = rope_reference(key.float(), cos_cache, sin_cache, 0).to(key.dtype)
    assert_tensors_close(key_cache[:, :6], expected)
    assert torch.equal(key_cache[:, :5], history_key)
    assert torch.equal(value_cache[:, :5], history_value)
    assert torch.equal(value_cache[:, :6], value)
    assert (key_cache[:, 6:] == -17).all().item()
    assert (value_cache[:, 6:] == 23).all().item()


@pytest.mark.parametrize("shape,start_pos", [((0, 2, 2, 8), 1), ((2, 0, 2, 8), 8)])
def test_empty(shape, start_pos):
    key = torch.empty(shape, device="cuda")
    value = torch.empty_like(key)
    key_cache = torch.full((2, 8, 2, 8), -17.0, device="cuda")
    value_cache = torch.full_like(key_cache, 23)
    cos_cache, sin_cache = build_rope_cache(8, 8)
    fused_rope_kv_cache_append_(
        key, value, key_cache, value_cache, cos_cache, sin_cache, start_pos
    )
    assert (key_cache == -17).all().item()
    assert (value_cache == 23).all().item()


def test_storage_offset():
    shape = (2, 3, 2, 8)
    cache_shape = (2, 10, 2, 8)

    def offset_tensor(shape):
        storage = torch.randn(math.prod(shape) + 1, device="cuda")
        return storage[1:].view(shape)

    key, value = offset_tensor(shape), offset_tensor(shape)
    key_cache, value_cache = offset_tensor(cache_shape), offset_tensor(cache_shape)
    cos_cache, sin_cache = build_rope_cache(10, 8)
    expected = rope_reference(key, cos_cache, sin_cache, 4)

    fused_rope_kv_cache_append_(
        key, value, key_cache, value_cache, cos_cache, sin_cache, 4
    )
    assert_tensors_close(key_cache[:, 4:7], expected)
    assert torch.equal(value_cache[:, 4:7], value)


@pytest.mark.parametrize(
    "case",
    [
        "odd_dim", "table_short", "cache_short", "negative_position",
        "table_width", "table_dtype", "table_shape", "table_layout",
        "table_device", "table_grad", "table_alias", "source_alias",
        "output_alias", "value_dtype",
    ],
)
def test_invalid_inputs_do_not_write(case):
    head_dim = 5 if case == "odd_dim" else 8
    key = torch.ones((2, 2, 2, head_dim), device="cuda")
    value = torch.full_like(key, 2)
    key_cache = torch.full((2, 8, 2, head_dim), -17., device="cuda")
    value_cache = torch.full_like(key_cache, 23)
    cos_cache, sin_cache = build_rope_cache(10, 8)
    start_pos = 3

    if case == "table_short":
        cos_cache, sin_cache = build_rope_cache(4, 8)
    elif case == "cache_short":
        start_pos = 7  # cos/sin 足够，KV cache 不够
    elif case == "negative_position":
        start_pos = -1
    elif case == "table_width":
        cos_cache, sin_cache = build_rope_cache(10, 10)
    elif case == "table_dtype":
        cos_cache = cos_cache.half()
    elif case == "table_shape":
        sin_cache = sin_cache[:-1]
    elif case == "table_layout":
        cos_cache = torch.ones((4, 10), device="cuda").T
    elif case == "table_device":
        sin_cache = sin_cache.cpu()
    elif case == "table_grad":
        sin_cache.requires_grad_()
    elif case == "table_alias":
        cos_cache = key_cache.flatten()[:40].view(10, 4)
    elif case == "source_alias":
        key = key_cache.flatten()[:key.numel()].view_as(key)
    elif case == "output_alias":
        value_cache = key_cache
    elif case == "value_dtype":
        value = value.half()

    before_key = key_cache.clone()
    before_value = value_cache.clone()
    with pytest.raises(RuntimeError):
        fused_rope_kv_cache_append_(
            key, value, key_cache, value_cache, cos_cache, sin_cache, start_pos
        )
    assert torch.equal(key_cache, before_key)
    assert torch.equal(value_cache, before_value)


def test_current_stream():
    key = torch.zeros((2, 1, 2, 8), device="cuda")
    value = torch.zeros_like(key)
    key_cache = torch.zeros((2, 8, 2, 8), device="cuda")
    value_cache = torch.zeros_like(key_cache)
    cos_cache, sin_cache = build_rope_cache(8, 8)
    torch.cuda.synchronize()

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        torch.cuda._sleep(1_000_000)
        key.fill_(3)
        value.fill_(7)
        fused_rope_kv_cache_append_(
            key, value, key_cache, value_cache, cos_cache, sin_cache, 4
        )
        observed_key = key_cache[:, 4:5].clone()
        observed_value = value_cache[:, 4:5].clone()
        expected = rope_reference(key, cos_cache, sin_cache, 4)

    stream.synchronize()
    assert_tensors_close(observed_key, expected)
    assert torch.equal(observed_value, value)