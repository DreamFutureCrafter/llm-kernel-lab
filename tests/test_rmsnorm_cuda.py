from functools import partial

import pytest
import torch
import torch.nn.functional as functional

from llm_kernel_lab import (
    rms_norm_block,
    rms_norm_reference,
    rms_norm_warp,
)
from llm_kernel_lab.validation import assert_tensors_close

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"
)


@pytest.fixture(
    params=[
        rms_norm_block,
        rms_norm_warp,
        partial(rms_norm_warp, vectorized=True),
    ],
    ids=["block", "warp_scalar", "warp_vector_requested"],
)
def implementation(request):
    return request.param


@pytest.fixture(
    params=[torch.float32, torch.float16, torch.bfloat16],
    ids=["fp32", "fp16", "bf16"],
)
def dtype(request):
    if (
        request.param == torch.bfloat16
        and not torch.cuda.is_bf16_supported()
    ):
        pytest.skip("BF16 unavailable")
    return request.param


@pytest.mark.parametrize(
    "shape",
    [
        (17,), (2, 17), (1, 128), (7, 128), (9, 128),
        (3, 257), (2, 1024), (2, 4096), (4096, 32), (2, 3, 768),
    ],
)
def test_matches_reference(implementation, dtype, shape):       #正确性基础测试
    torch.manual_seed(42)
    input_tensor = torch.randn(shape, device="cuda", dtype=dtype)
    weight = torch.randn(shape[-1], device="cuda", dtype=dtype)

    actual = implementation(input_tensor, weight)
    expected = rms_norm_reference(input_tensor, weight)

    assert actual.shape == input_tensor.shape
    assert actual.dtype == input_tensor.dtype
    assert_tensors_close(actual, expected)

    torch_output = functional.rms_norm(
        input_tensor, (shape[-1],), weight, eps=1e-6
    )
    assert_tensors_close(actual, torch_output)


@pytest.mark.parametrize("scale", [1e-3, 1000.0])
def test_different_magnitudes(implementation, dtype, scale):        #数值范围鲁棒性
    torch.manual_seed(42)
    input_tensor = (
        torch.randn((9, 1024), device="cuda") * scale
    ).to(dtype)
    weight = (torch.randn(1024, device="cuda") * 0.25).to(dtype)

    actual = implementation(input_tensor, weight)
    expected = rms_norm_reference(input_tensor, weight)

    assert torch.isfinite(actual).all()
    assert_tensors_close(actual, expected)


def test_zero_input(implementation, dtype):     #零输入
    input_tensor = torch.zeros((9, 128), device="cuda", dtype=dtype)
    weight = torch.ones(128, device="cuda", dtype=dtype)

    actual = implementation(input_tensor, weight)

    assert_tensors_close(actual, input_tensor)


def test_zero_rows(implementation, dtype):  #空张量
    input_tensor = torch.empty((0, 128), device="cuda", dtype=dtype)
    weight = torch.ones(128, device="cuda", dtype=dtype)

    actual = implementation(input_tensor, weight)

    assert actual.shape == input_tensor.shape
    assert actual.dtype == dtype
    assert actual.numel() == 0


@pytest.mark.parametrize("offset_input,offset_weight", [(True, False), (False, True)])
def test_contiguous_but_misaligned(implementation, dtype, offset_input, offset_weight): # 对齐边界，验证实现能否正确处理“连续但未 16 字节对齐”的输入
    input_storage = torch.randn(9 * 128 + 1, device="cuda", dtype=dtype)
    weight_storage = torch.randn(129, device="cuda", dtype=dtype)

    input_offset = int(offset_input)
    weight_offset = int(offset_weight)

    input_tensor = input_storage[input_offset : input_offset + 9 * 128].view(9, 128)
    weight = weight_storage[weight_offset : weight_offset + 128]

    assert input_tensor.is_contiguous()
    assert weight.is_contiguous()
    if offset_input:
        assert input_tensor.data_ptr() % 16 != 0
    if offset_weight:
        assert weight.data_ptr() % 16 != 0

    actual = implementation(input_tensor, weight)
    expected = rms_norm_reference(input_tensor, weight)

    assert_tensors_close(actual, expected)


@pytest.mark.parametrize("hidden_size", [128, 257])
def test_uses_current_stream(implementation, dtype, hidden_size):   #CUDA Stream 正确性
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        input_tensor = torch.empty(
            (128, hidden_size), device="cuda", dtype=dtype
        )
        weight = torch.empty(hidden_size, device="cuda", dtype=dtype)
        # 仅用于测试：延迟生产者，让错误的 Stream 使用更容易暴露。
        torch.cuda._sleep(1_000_000)
        input_tensor.normal_()
        weight.normal_()
        actual = implementation(input_tensor, weight)
        expected = rms_norm_reference(input_tensor, weight)
    stream.synchronize()

    assert_tensors_close(actual, expected)


def test_rejects_wrong_weight_size(implementation):     #参数校验
    input_tensor = torch.randn((2, 128), device="cuda")
    weight = torch.randn(64, device="cuda")

    with pytest.raises(
        RuntimeError, match="weight size must equal input hidden size"
    ):
        implementation(input_tensor, weight)


def test_rejects_cpu_input(implementation): #设备校验
    input_tensor = torch.randn((2, 128))
    weight = torch.ones(128, device="cuda")

    with pytest.raises(RuntimeError, match="input_tensor must be a"):
        implementation(input_tensor, weight)