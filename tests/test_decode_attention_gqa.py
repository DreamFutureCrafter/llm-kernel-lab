import pytest
import torch

from llm_kernel_lab import (
    decode_attention_gqa,
    decode_attention_gqa_reference,
    decode_attention_online,
)
from llm_kernel_lab.validation import assert_tensors_close


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"
)


def test_head_mapping_and_lengths_by_hand():
    query = torch.zeros((2, 1, 4, 1), device="cuda")

    values = torch.tensor(
        [
            [
                [10.0, 100.0],
                [float("nan"), float("nan")],
                [float("nan"), float("nan")],
            ],
            [
                [2.0, 20.0],
                [4.0, 40.0],
                [6.0, 60.0],
            ],
        ],
        device="cuda",
    ).unsqueeze(-1)

    keys = torch.zeros_like(values)
    keys[0, 1:] = float("nan")
    lengths = torch.tensor([1, 3], dtype=torch.int64, device="cpu")

    expected = torch.tensor(
        [[10.0, 10.0, 100.0, 100.0], [4.0, 4.0, 40.0, 40.0]],
        device="cuda",
    ).reshape_as(query)

    for num_splits in [1, 4, 8, 32]:
        actual = decode_attention_gqa(
            query, keys, values, lengths, num_splits
        )
        assert_tensors_close(actual, expected)


@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float16, torch.bfloat16]
)
@pytest.mark.parametrize(
    "num_query_heads,num_kv_heads,head_dim,lengths_list,num_splits",
    [
        (4, 4, 33, [7, 65], 1),
        (8, 2, 128, [1, 65, 257], 8),
        (6, 2, 129, [129, 2, 64], 4),
        (8, 1, 7, [3, 17], 32),
        (4, 2, 256, [64, 1], 4),
    ],
)
def test_reference_and_poisoned_suffix(
    dtype,
    num_query_heads,
    num_kv_heads,
    head_dim,
    lengths_list,
    num_splits,
):
    torch.manual_seed(18)

    batch_size = len(lengths_list)
    capacity = max(lengths_list) + 3

    query = torch.randn(
        (batch_size, 1, num_query_heads, head_dim),
        device="cuda",
        dtype=dtype,
    )
    keys = torch.full(
        (batch_size + 1, capacity, num_kv_heads, head_dim),
        float("nan"),
        device="cuda",
        dtype=dtype,
    )
    values = torch.full_like(keys, float("nan"))
    lengths = torch.tensor(lengths_list, dtype=torch.int64, device="cpu")

    for batch_index, valid_length in enumerate(lengths_list):
        keys[batch_index, :valid_length].normal_()
        values[batch_index, :valid_length].normal_()

    inputs = (query, keys, values, lengths)
    snapshots = [tensor.clone() for tensor in inputs]

    expected = decode_attention_gqa_reference(*inputs)
    actual = decode_attention_gqa(*inputs, num_splits)

    assert torch.isfinite(actual).all().item()
    assert actual.data_ptr() != query.data_ptr()
    assert_tensors_close(actual, expected)

    for tensor, before in zip(inputs, snapshots):
        torch.testing.assert_close(
            tensor, before, rtol=0, atol=0, equal_nan=True
        )


def test_equal_heads_equal_lengths_match_day17():
    torch.manual_seed(19)

    query = torch.randn((4, 1, 8, 128), device="cuda", dtype=torch.float16)
    keys = torch.randn((4, 129, 8, 128), device="cuda", dtype=query.dtype)
    values = torch.randn_like(keys)
    lengths = torch.full((4,), 129, dtype=torch.int64, device="cpu")

    for num_splits in [1, 4]:
        expected = decode_attention_online(query, keys, values, 129, num_splits)
        actual = decode_attention_gqa(query, keys, values, lengths, num_splits)
        assert_tensors_close(actual, expected)


def test_batch_crosses_metadata_group():
    # 第 33 个请求属于第二组。用不同的 V 和长度检测切片是否错位。
    query = torch.zeros((33, 1, 2, 1), device="cuda")
    keys = torch.zeros((33, 3, 1, 1), device="cuda")
    values = torch.arange(99, device="cuda", dtype=query.dtype).view_as(keys)
    lengths = torch.tensor([1, 2, 3] * 11, dtype=torch.int64, device="cpu")

    expected = decode_attention_gqa_reference(query, keys, values, lengths)
    actual = decode_attention_gqa(query, keys, values, lengths, 4)

    assert_tensors_close(actual, expected)


def test_current_stream():
    query = torch.zeros((2, 1, 4, 8), device="cuda")
    keys = torch.zeros((2, 9, 2, 8), device="cuda")
    values = torch.zeros_like(keys)
    lengths = torch.tensor([1, 9], dtype=torch.int64, device="cpu")

    torch.cuda.synchronize()
    stream = torch.cuda.Stream()

    with torch.cuda.stream(stream):
        torch.cuda._sleep(1_000_000)
        values.fill_(7)
        observed = decode_attention_gqa(query, keys, values, lengths, 4).clone()

    stream.synchronize()
    assert_tensors_close(observed, torch.full_like(observed, 7))


def test_empty_batch():
    query = torch.empty((0, 1, 4, 8), device="cuda")
    cache = torch.empty((1, 3, 2, 8), device="cuda")
    lengths = torch.empty(0, dtype=torch.int64, device="cpu")

    output = decode_attention_gqa(query, cache, cache, lengths, 4)

    assert output.shape == query.shape
    assert output.device == query.device
    assert output.dtype == query.dtype


@pytest.mark.parametrize(
    "case",
    [
        "zero", "overflow", "count", "rank", "float", "gpu", "stride",
        "heads", "zero_kv_heads", "split_zero", "split_high",
    ],
)
def test_invalid_inputs(case):
    query = torch.zeros((2, 1, 4, 8), device="cuda")
    cache = torch.zeros((2, 8, 2, 8), device="cuda")
    lengths = torch.tensor([2, 8], dtype=torch.int64, device="cpu")
    num_splits = 4

    if case == "zero":
        lengths[0] = 0
    elif case == "overflow":
        lengths[1] = 9
    elif case == "count":
        lengths = lengths[:1]
    elif case == "rank":
        lengths = lengths.view(2, 1)
    elif case == "float":
        lengths = lengths.float()
    elif case == "gpu":
        lengths = lengths.cuda()
    elif case == "stride":
        lengths = torch.tensor([2, 0, 8, 0], device="cpu")[::2]
    elif case == "heads":
        query = torch.zeros((2, 1, 3, 8), device="cuda")
    elif case == "zero_kv_heads":
        cache = torch.empty((2, 8, 0, 8), device="cuda")
    elif case == "split_zero":
        num_splits = 0
    elif case == "split_high":
        num_splits = 33

    with pytest.raises(RuntimeError):
        decode_attention_gqa(query, cache, cache, lengths, num_splits)