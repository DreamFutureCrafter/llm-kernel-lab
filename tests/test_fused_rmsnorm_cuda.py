from functools import partial
import pytest
import torch
from llm_kernel_lab import add_rms_norm_unfused,fused_add_rms_norm,fused_add_rms_norm_reference
from llm_kernel_lab.validation import assert_tensors_close

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA required",
)

@pytest.fixture(
    params=[
        partial(fused_add_rms_norm, cache_values=False),
        partial(fused_add_rms_norm, cache_values=True),
    ],
    ids=["fused_reread", "fused_cache_requested"],
)
def implementation(request):
    return request.param

@pytest.fixture(
    params=[
        torch.float32,
        torch.float16,
        torch.bfloat16,
    ],
    ids=["fp32", "fp16", "bf16"],
)
def dtype(request):
    if (request.param == torch.bfloat16 and not torch.cuda.is_bf16_supported()):
        pytest.skip("BF16 unavailable")

    return request.param

@pytest.mark.parametrize(
    "shape",
    [
        (17,),
        (1, 32),
        (7, 128),
        (9, 257),
        (32, 1024),
        (9, 1025),
        (2, 4096),
        (2, 3, 768),
    ],
)
def test_matches_reference(implementation, dtype, shape,):
    torch.manual_seed(42)

    input_tensor = torch.randn(shape,device="cuda",dtype=dtype,)
    residual = torch.randn_like(input_tensor)
    weight = torch.randn(shape[-1],device="cuda",dtype=dtype,)

    input_before = input_tensor.clone()
    residual_before = residual.clone()
    weight_before = weight.clone()

    actual_output, actual_residual = implementation(input_tensor,residual,weight)

    expected_output, expected_residual = (
        fused_add_rms_norm_reference(input_tensor,residual,weight)
    )

    assert_tensors_close(actual_output,expected_output)

    # residual 输出不包含归约，应严格核对相加与舍入结果。
    assert_tensors_close(
        actual_residual,
        expected_residual,
        rtol=0.0,
        atol=0.0,
    )

    assert_tensors_close(input_tensor,input_before,rtol=0.0,atol=0.0)
    assert_tensors_close(residual,residual_before,rtol=0.0,atol=0.0)
    assert_tensors_close(weight,weight_before,rtol=0.0,atol=0.0)

    assert actual_output.data_ptr() != input_tensor.data_ptr()
    assert actual_residual.data_ptr() != residual.data_ptr()
    assert actual_output.data_ptr() != actual_residual.data_ptr()

def test_matches_unfused(implementation, dtype,):
    torch.manual_seed(42)

    input_tensor = torch.randn((32, 1024),device="cuda",dtype=dtype,)
    residual = torch.randn_like(input_tensor)
    weight = torch.randn(1024,device="cuda",dtype=dtype,)

    actual_output, actual_residual = implementation(input_tensor,residual,weight)

    expected_output, expected_residual = add_rms_norm_unfused(
        input_tensor, residual, weight, vectorized=False
    )

    assert_tensors_close(actual_output,expected_output)
    assert_tensors_close(
        actual_residual, expected_residual,
        rtol=0.0, atol=0.0,
    )

def test_rounding_contract(implementation,):
    input_tensor = torch.tensor(
        [[1.0, 2.0, 1.0, 2.0]],
        device="cuda",
        dtype=torch.float16,
    )

    residual = torch.full_like(input_tensor,2.0 ** -11)

    weight = torch.ones(4,device="cuda",dtype=torch.float16,)

    actual_output, actual_residual = implementation(input_tensor,residual,weight)

    expected_output, expected_residual = (
        fused_add_rms_norm_reference(input_tensor,residual,weight)
    )

    assert_tensors_close(
        actual_residual, expected_residual,
        rtol=0.0, atol=0.0,
    )
    assert_tensors_close(actual_output,expected_output)

    # 证明 FP32 相加结果与舍入后的 residual 并非同一数值。
    unrounded_sum = input_tensor.float() + residual.float()

    assert not torch.equal(unrounded_sum,expected_residual.float(),)

def test_zero_rows(implementation, dtype,):
    input_tensor = torch.empty((0, 128),device="cuda",dtype=dtype,)
    residual = torch.empty_like(input_tensor)
    weight = torch.ones(128,device="cuda",dtype=dtype,)

    output_tensor, residual_output = implementation(input_tensor,residual,weight)

    for result in (output_tensor, residual_output):
        assert result.shape == input_tensor.shape
        assert result.dtype == dtype
        assert result.numel() == 0

def test_cancellation(implementation, dtype,):
    input_tensor = torch.randn((9, 257),device="cuda",dtype=dtype,)
    residual = -input_tensor
    weight = torch.ones(257,device="cuda",dtype=dtype,)

    output_tensor, residual_output = implementation(input_tensor,residual,weight)

    expected = torch.zeros_like(input_tensor)

    assert_tensors_close(residual_output,expected,rtol=0.0,atol=0.0,)
    assert_tensors_close(output_tensor,expected,rtol=0.0,atol=0.0,)

def test_large_values(implementation, dtype,):
    input_tensor = torch.full((9, 128),1000.0,device="cuda",dtype=dtype,)
    residual = torch.full_like(input_tensor, 1000.0)
    weight = torch.ones(128,device="cuda",dtype=dtype,)

    actual_output, actual_residual = implementation(input_tensor,residual,weight)

    expected_output, expected_residual = (
        fused_add_rms_norm_reference(input_tensor,residual,weight)
    )

    assert torch.isfinite(actual_output).all()
    assert_tensors_close(actual_output,expected_output)
    assert_tensors_close(
        actual_residual, expected_residual,
        rtol=0.0, atol=0.0,
    )

def test_contiguous_offset_inputs(implementation, dtype,):
    shape = (9, 128)
    num_elements = 9 * 128

    input_storage = torch.randn(num_elements + 1,device="cuda",dtype=dtype,)
    residual_storage = torch.randn(num_elements + 1,device="cuda",dtype=dtype,)
    weight_storage = torch.randn(129,device="cuda",dtype=dtype,)

    input_tensor = input_storage[1:].view(shape)
    residual = residual_storage[1:].view(shape)
    weight = weight_storage[1:]

    assert input_tensor.is_contiguous()
    assert residual.is_contiguous()
    assert weight.is_contiguous()

    actual_output, actual_residual = implementation(input_tensor,residual,weight)

    expected_output, expected_residual = (
        fused_add_rms_norm_reference(input_tensor,residual,weight)
    )

    assert_tensors_close(actual_output,expected_output)
    assert_tensors_close(
        actual_residual, expected_residual,
        rtol=0.0, atol=0.0,
    )

@pytest.mark.parametrize("hidden_size", [257, 1025])
def test_current_stream(implementation, dtype, hidden_size,):
    stream = torch.cuda.Stream()

    with torch.cuda.stream(stream):
        input_tensor = torch.empty((9, hidden_size),device="cuda",dtype=dtype,)
        residual = torch.empty_like(input_tensor)
        weight = torch.empty(hidden_size,device="cuda",dtype=dtype,)

        torch.cuda._sleep(1_000_000)

        input_tensor.normal_()
        residual.normal_()
        weight.normal_()

        actual_output, actual_residual = implementation(input_tensor,residual,weight)

        expected_output, expected_residual = (
            fused_add_rms_norm_reference(input_tensor,residual,weight)
        )

    stream.synchronize()

    assert_tensors_close(actual_output,expected_output)
    assert_tensors_close(
        actual_residual, expected_residual,
        rtol=0.0, atol=0.0,
    )

@pytest.mark.parametrize(
    "case, message",
    [
        ("input_cpu", "input_tensor must be a CUDA tensor"),
        ("residual_cpu", "residual must be a CUDA tensor"),
        ("weight_cpu", "weight must be a CUDA tensor"),
        ("shape", "must have the same shape"),
        ("residual_dtype", "must have the same dtype"),
        ("weight_dtype", "must have the same dtype"),
        ("float64", "float32, float16 or bfloat16"),
        ("input_layout", "input_tensor must be contiguous"),
        ("residual_layout", "residual must be contiguous"),
        ("weight_layout", "weight must be contiguous"),
        ("weight_size", "weight size must equal"),
        ("zero_hidden", "hidden size must be positive"),
        ("requires_grad", "forward-only"),
    ],
)
def test_invalid_inputs(implementation, case, message,):
    input_tensor = torch.randn((2, 128), device="cuda")
    residual = torch.randn_like(input_tensor)
    weight = torch.ones(128, device="cuda")

    if case == "input_cpu":
        input_tensor = input_tensor.cpu()
    elif case == "residual_cpu":
        residual = residual.cpu()
    elif case == "weight_cpu":
        weight = weight.cpu()
    elif case == "shape":
        residual = torch.randn((1, 128), device="cuda")
    elif case == "residual_dtype":
        residual = residual.half()
    elif case == "weight_dtype":
        weight = weight.half()
    elif case == "float64":
        input_tensor = input_tensor.double()
        residual = residual.double()
        weight = weight.double()
    elif case == "input_layout":
        input_tensor = torch.randn((128, 2),device="cuda").transpose(0, 1)
    elif case == "residual_layout":
        residual = torch.randn((128, 2),device="cuda").transpose(0, 1)
    elif case == "weight_layout":
        weight = torch.ones(256, device="cuda")[::2]
    elif case == "weight_size":
        weight = torch.ones(64, device="cuda")
    elif case == "zero_hidden":
        input_tensor = torch.empty((2, 0), device="cuda")
        residual = torch.empty_like(input_tensor)
        weight = torch.empty(0, device="cuda")
    elif case == "requires_grad":
        input_tensor.requires_grad_()

    with pytest.raises(RuntimeError, match=message):
        implementation(input_tensor, residual, weight)

@pytest.mark.parametrize(
    "epsilon",
    [0.0, -1e-6, float("nan"), float("inf")],
)
def test_invalid_epsilon(implementation, epsilon,):
    input_tensor = torch.randn((2, 128), device="cuda")
    residual = torch.randn_like(input_tensor)
    weight = torch.ones(128, device="cuda")

    with pytest.raises(
        RuntimeError,
        match="epsilon must be finite and positive",
    ):
        implementation(input_tensor,residual,weight,epsilon,)