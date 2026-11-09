import pytest
import torch

from llm_kernel_lab import build_rope_cache, rope_optimized
from llm_kernel_lab import kv_cache_append_, kv_cache_append_reference_


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is required"
)

DTYPES = [torch.float32, torch.float16, torch.bfloat16]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "shape,capacity,start_pos",
    [
        ((1, 1, 8, 128), 16, 0),
        ((2, 3, 4, 8), 11, 4),
        ((2, 7, 3, 5), 11, 4),       # 奇数 D，恰好写到末尾
        ((4, 1, 8, 128), 64, 63),    # decode 最后一个合法槽位
    ],
)
def test_matches_reference_and_preserves_cache(dtype, shape, capacity, start_pos):
    torch.manual_seed(42)
    batch_size, _, num_kv_heads, head_dim = shape
    key_tensor = torch.randn(shape, device="cuda", dtype=dtype)
    value_tensor = torch.randn_like(key_tensor)
    key_before = key_tensor.clone()
    value_before = value_tensor.clone()

    # 多分配一个未使用的 batch。整张 cache 的比较会覆盖它。
    cache_shape = (batch_size + 1, capacity, num_kv_heads, head_dim)
    key_cache = torch.full(cache_shape, -17, device="cuda", dtype=dtype)
    value_cache = torch.full_like(key_cache, 23)
    expected_key = key_cache.clone()
    expected_value = value_cache.clone()

    key_pointer = key_cache.data_ptr()
    value_pointer = value_cache.data_ptr()
    key_version = key_cache._version
    value_version = value_cache._version

    kv_cache_append_reference_(
        key_tensor, value_tensor, expected_key, expected_value, start_pos
    )
    result = kv_cache_append_(
        key_tensor, value_tensor, key_cache, value_cache, start_pos
    )

    assert result is None
    assert key_cache.data_ptr() == key_pointer
    assert value_cache.data_ptr() == value_pointer
    assert key_cache._version > key_version
    assert value_cache._version > value_version
    assert torch.equal(key_cache, expected_key)
    assert torch.equal(value_cache, expected_value)
    assert torch.equal(key_tensor, key_before)
    assert torch.equal(value_tensor, value_before)


def test_rope_prefill_then_decode():
    # Day 13 和 Day 14 的实际衔接：先写 5 个 token，再写 1 个。
    torch.manual_seed(13)
    dtype = torch.float16
    batch_size, num_kv_heads, head_dim = 2, 8, 128
    cache_shape = (batch_size, 10, num_kv_heads, head_dim)
    key_cache = torch.full(cache_shape, -17, device="cuda", dtype=dtype)
    value_cache = torch.full_like(key_cache, 23)
    cos_cache, sin_cache = build_rope_cache(10, head_dim)

    written_keys = []
    written_values = []
    valid_length = 0

    for sequence_length in (5, 1):
        shape = (batch_size, sequence_length, num_kv_heads, head_dim)
        key_tensor = torch.randn(shape, device="cuda", dtype=dtype)
        value_tensor = torch.randn_like(key_tensor)
        key_rotated = rope_optimized(
            key_tensor, cos_cache, sin_cache, valid_length, vectorized=False
        )
        kv_cache_append_(
            key_rotated, value_tensor, key_cache, value_cache, valid_length
        )

        written_keys.append(key_rotated)
        written_values.append(value_tensor)
        valid_length += sequence_length
        assert torch.equal(key_cache[:, :valid_length], torch.cat(written_keys, dim=1))
        assert torch.equal(value_cache[:, :valid_length], torch.cat(written_values, dim=1))

    assert valid_length == 6
    assert (key_cache[:, 6:] == -17).all().item()
    assert (value_cache[:, 6:] == 23).all().item()


@pytest.mark.parametrize("shape,start_pos", [((0, 2, 3, 5), 1), ((2, 0, 3, 5), 8)])
def test_empty_append(shape, start_pos):
    key_tensor = torch.empty(shape, device="cuda")
    value_tensor = torch.empty_like(key_tensor)
    key_cache = torch.full((3, 8, 3, 5), -1.0, device="cuda")
    value_cache = torch.full_like(key_cache, -2.0)

    kv_cache_append_(key_tensor, value_tensor, key_cache, value_cache, start_pos)

    assert (key_cache == -1).all().item()
    assert (value_cache == -2).all().item()


def test_offset_storage_and_rewrite():
    # 连续但有 storage offset 的输入；对同一位置再次写入新数据。
    storage = torch.arange(25, dtype=torch.float32, device="cuda")
    key_tensor = storage[1:].view(2, 2, 2, 3)
    assert key_tensor.is_contiguous()
    value_tensor = key_tensor + 100
    key_cache = torch.zeros((2, 6, 2, 3), device="cuda")
    value_cache = torch.zeros_like(key_cache)

    kv_cache_append_(key_tensor, value_tensor, key_cache, value_cache, 2)
    kv_cache_append_(value_tensor, key_tensor, key_cache, value_cache, 2)

    assert torch.equal(key_cache[:, 2:4], value_tensor)
    assert torch.equal(value_cache[:, 2:4], key_tensor)
    assert torch.count_nonzero(key_cache[:, :2]).item() == 0
    assert torch.count_nonzero(value_cache[:, 4:]).item() == 0


def test_bit_patterns():
    # 普通浮点比较不能区分 +0/-0，而且 NaN 不等于自身。
    bits = torch.tensor(
        [0, -2147483648, 0x7FC01234, 0x7F800000],
        device="cuda", dtype=torch.int32,
    )
    key_tensor = bits.view(torch.float32).reshape(1, 1, 1, 4)
    key_cache = torch.empty_like(key_tensor)
    value_cache = torch.empty_like(key_tensor)

    kv_cache_append_(key_tensor, key_tensor, key_cache, value_cache, 0)

    assert torch.equal(key_cache.view(torch.int32).reshape(-1), bits)
    assert torch.equal(value_cache.view(torch.int32).reshape(-1), bits)


@pytest.mark.parametrize(
    "case",
    [
        "negative", "overflow", "batch", "input_shape", "cache_shape",
        "head_count", "dtype", "unsupported", "layout", "cpu",
        "cache_alias", "source_alias", "partial_alias", "grad",
    ],
)
def test_invalid_input_leaves_caches_unchanged(case):
    key_tensor = torch.ones((2, 2, 2, 4), device="cuda")
    value_tensor = torch.full_like(key_tensor, 2)
    key_cache = torch.full((2, 4, 2, 4), -1.0, device="cuda")
    value_cache = torch.full_like(key_cache, -2)
    start_pos = 1

    if case == "negative":
        start_pos = -1
    elif case == "overflow":
        start_pos = 3
    elif case == "batch":
        key_cache, value_cache = key_cache[:1], value_cache[:1]
    elif case == "input_shape":
        value_tensor = value_tensor[:1]
    elif case == "cache_shape":
        value_cache = value_cache[:1]
    elif case == "head_count":
        key_tensor = key_tensor.reshape(2, 2, 1, 8)
        value_tensor = value_tensor.reshape_as(key_tensor)
    elif case == "dtype":
        value_tensor = value_tensor.half()
    elif case == "unsupported":
        key_tensor, value_tensor = key_tensor.double(), value_tensor.double()
        key_cache, value_cache = key_cache.double(), value_cache.double()
    elif case == "layout":
        key_tensor = key_tensor.transpose(1, 2)
    elif case == "cpu":
        value_tensor = value_tensor.cpu()
    elif case == "cache_alias":
        value_cache = key_cache
    elif case == "source_alias":
        key_tensor = key_cache.flatten()[:32].view(2, 2, 2, 4)
    elif case == "partial_alias":
        storage = torch.zeros(65, device="cuda")
        key_cache = storage[:64].view(2, 4, 2, 4)
        value_cache = storage[1:].view(2, 4, 2, 4)
    elif case == "grad":
        key_cache.requires_grad_()

    key_before = key_cache.detach().clone()
    value_before = value_cache.detach().clone()

    with pytest.raises(RuntimeError):
        kv_cache_append_(key_tensor, value_tensor, key_cache, value_cache, start_pos)

    assert torch.equal(key_cache, key_before)
    assert torch.equal(value_cache, value_before)


def test_current_stream():
    key_tensor = torch.zeros((2, 1, 4, 8), device="cuda")
    value_tensor = torch.zeros_like(key_tensor)
    key_cache = torch.zeros((2, 8, 4, 8), device="cuda")
    value_cache = torch.zeros_like(key_cache)
    torch.cuda.synchronize()

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        torch.cuda._sleep(1_000_000)
        key_tensor.fill_(3)
        value_tensor.fill_(7)
        kv_cache_append_(key_tensor, value_tensor, key_cache, value_cache, 4)
        observed_key = key_cache[:, 4].clone()
        observed_value = value_cache[:, 4].clone()

    stream.synchronize()
    assert (observed_key == 3).all().item()
    assert (observed_value == 7).all().item()