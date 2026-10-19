import pytest
import torch

from llm_kernel_lab import fused_add_rms_norm_reference
from llm_kernel_lab import fused_add_rms_norm_triton
from llm_kernel_lab import rms_norm_reference
from llm_kernel_lab import rms_norm_triton
from llm_kernel_lab.validation import assert_tensors_close


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA required",
)


@pytest.fixture(
    params=[
        torch.float32,
        torch.float16,
        torch.bfloat16,
    ],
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
        (17,),
        (1, 32),
        (7, 128),
        (9, 257),
        (32, 1024),
        (9, 1025),
        (2, 4096),
        (2, 8192),
        (2, 3, 768),
    ],
)
def test_matches_reference(dtype, shape):       #验证计算结果是否和标准结果一致
    torch.manual_seed(42)

    input_tensor = torch.randn(
        shape,
        device="cuda",
        dtype=dtype,
    )
    residual = torch.randn_like(input_tensor)
    weight = torch.randn(
        shape[-1],
        device="cuda",
        dtype=dtype,
    )

    input_before = input_tensor.clone()
    residual_before = residual.clone()
    weight_before = weight.clone()

    actual_norm = rms_norm_triton(input_tensor, weight)
    expected_norm = rms_norm_reference(input_tensor, weight)

    assert_tensors_close(actual_norm, expected_norm)

    actual_output, actual_residual = fused_add_rms_norm_triton(
        input_tensor,
        residual,
        weight,
    )
    expected_output, expected_residual = (
        fused_add_rms_norm_reference(
            input_tensor,
            residual,
            weight,
        )
    )

    assert_tensors_close(actual_output, expected_output)
    assert_tensors_close(
        actual_residual,
        expected_residual,
        rtol=0.0,
        atol=0.0,
    )

    for actual, expected in (
        (input_tensor, input_before),
        (residual, residual_before),
        (weight, weight_before),
    ):
        assert_tensors_close(
            actual,
            expected,
            rtol=0.0,
            atol=0.0,
        )

    input_pointers = {
        input_tensor.data_ptr(),
        residual.data_ptr(),
        weight.data_ptr(),
    }

    assert actual_output.data_ptr() not in input_pointers
    assert actual_residual.data_ptr() not in input_pointers
    assert actual_output.data_ptr() != actual_residual.data_ptr()


@pytest.mark.parametrize("num_warps", [1, 2, 4, 8])
def test_num_warps(num_warps):      #验证不同线程配置下，计算逻辑仍然正确
    torch.manual_seed(7)

    input_tensor = torch.randn(
        (9, 1024),
        device="cuda",
        dtype=torch.float16,
    )
    residual = torch.randn_like(input_tensor)
    weight = torch.randn(
        1024,
        device="cuda",
        dtype=torch.float16,
    )

    actual_norm = rms_norm_triton(
        input_tensor,
        weight,
        num_warps=num_warps,
    )
    expected_norm = rms_norm_reference(input_tensor, weight)

    assert_tensors_close(actual_norm, expected_norm)

    actual_output, actual_residual = fused_add_rms_norm_triton(
        input_tensor,
        residual,
        weight,
        num_warps=num_warps,
    )
    expected_output, expected_residual = (
        fused_add_rms_norm_reference(
            input_tensor,
            residual,
            weight,
        )
    )

    assert_tensors_close(actual_output, expected_output)
    assert_tensors_close(
        actual_residual,
        expected_residual,
        rtol=0.0,
        atol=0.0,
    )


def test_rounding_contract():   #数值语义测试
    input_tensor = torch.tensor(
        [[1.0, 2.0, 1.0, 2.0]],
        device="cuda",
        dtype=torch.float16,
    )
    residual = torch.full_like(input_tensor, 2.0 ** -11)
    weight = torch.ones(
        4,
        device="cuda",
        dtype=torch.float16,
    )

    actual_output, actual_residual = fused_add_rms_norm_triton(
        input_tensor,
        residual,
        weight,
    )
    expected_output, expected_residual = (
        fused_add_rms_norm_reference(
            input_tensor,
            residual,
            weight,
        )
    )

    assert_tensors_close(
        actual_residual,
        expected_residual,
        rtol=0.0,
        atol=0.0,
    )
    assert_tensors_close(actual_output, expected_output)

    unrounded_sum = input_tensor.float() + residual.float()

    assert not torch.equal(
        unrounded_sum,
        expected_residual.float(),
    )


def test_zero_rows(dtype):
    input_tensor = torch.empty(
        (0, 128),
        device="cuda",
        dtype=dtype,
    )
    residual = torch.empty_like(input_tensor)
    weight = torch.ones(128, device="cuda", dtype=dtype)

    output_norm = rms_norm_triton(input_tensor, weight)
    output_tensor, residual_output = fused_add_rms_norm_triton(
        input_tensor,
        residual,
        weight,
    )

    for result in (output_norm, output_tensor, residual_output):
        assert result.shape == input_tensor.shape
        assert result.dtype == dtype
        assert result.device == input_tensor.device
        assert result.numel() == 0


@pytest.mark.parametrize("case", ["large", "cancellation", "offset"])
def test_special_values(dtype, case):
    shape = (9, 128)

    if case == "offset":
        num_elements = 9 * 128

        input_tensor = torch.randn(
            num_elements + 1,
            device="cuda",
            dtype=dtype,
        )[1:].view(shape)

        residual = torch.randn(
            num_elements + 1,
            device="cuda",
            dtype=dtype,
        )[1:].view(shape)

        weight = torch.randn(
            129,
            device="cuda",
            dtype=dtype,
        )[1:]
    else:
        input_tensor = torch.full(
            shape,
            1000.0,
            device="cuda",
            dtype=dtype,
        )
        residual = (
            -input_tensor
            if case == "cancellation"
            else torch.full_like(input_tensor, 1000.0)
        )
        weight = torch.ones(128, device="cuda", dtype=dtype)

    actual_output, actual_residual = fused_add_rms_norm_triton(
        input_tensor,
        residual,
        weight,
    )
    expected_output, expected_residual = (
        fused_add_rms_norm_reference(
            input_tensor,
            residual,
            weight,
        )
    )

    assert torch.isfinite(actual_output).all()
    assert_tensors_close(actual_output, expected_output)
    assert_tensors_close(
        actual_residual,
        expected_residual,
        rtol=0.0,
        atol=0.0,
    )


def test_current_stream():
    input_tensor = torch.zeros(
        (9, 257),
        device="cuda",
        dtype=torch.float16,
    )
    residual = torch.zeros_like(input_tensor)
    weight = torch.ones(
        257,
        device="cuda",
        dtype=torch.float16,
    )

    # 先完成 JIT，避免首次编译延迟掩盖错误的 Stream 使用。
    rms_norm_triton(input_tensor, weight)
    fused_add_rms_norm_triton(input_tensor, residual, weight)
    torch.cuda.synchronize()

    stream = torch.cuda.Stream()

    with torch.cuda.stream(stream):
        torch.cuda._sleep(1_000_000)

        input_tensor.normal_()
        residual.normal_()
        weight.normal_()

        actual_norm = rms_norm_triton(input_tensor, weight)
        expected_norm = rms_norm_reference(input_tensor, weight)

        actual_output, actual_residual = fused_add_rms_norm_triton(
            input_tensor,
            residual,
            weight,
        )
        expected_output, expected_residual = (
            fused_add_rms_norm_reference(
                input_tensor,
                residual,
                weight,
            )
        )

    stream.synchronize()

    assert_tensors_close(actual_norm, expected_norm)
    assert_tensors_close(actual_output, expected_output)
    assert_tensors_close(
        actual_residual,
        expected_residual,
        rtol=0.0,
        atol=0.0,
    )


@pytest.mark.parametrize(
    "case",
    [
        "input_cpu",
        "residual_cpu",
        "weight_cpu",
        "float64",
        "residual_dtype",
        "weight_dtype",
        "residual_shape",
        "input_layout",
        "weight_layout",
        "weight_size",
        "zero_hidden",
        "too_wide",
        "requires_grad",
    ],
)
def test_invalid_inputs(case):
    input_tensor = torch.randn((2, 128), device="cuda")
    residual = torch.randn_like(input_tensor)
    weight = torch.ones(128, device="cuda")

    if case == "input_cpu":
        input_tensor = input_tensor.cpu()
    elif case == "residual_cpu":
        residual = residual.cpu()
    elif case == "weight_cpu":
        weight = weight.cpu()
    elif case == "float64":
        input_tensor = input_tensor.double()
        residual = residual.double()
        weight = weight.double()
    elif case == "residual_dtype":
        residual = residual.half()
    elif case == "weight_dtype":
        weight = weight.half()
    elif case == "residual_shape":
        residual = residual[:1]
    elif case == "input_layout":
        input_tensor = torch.randn(
            (128, 2), device="cuda"
        ).transpose(0, 1)
    elif case == "weight_layout":
        weight = torch.ones(256, device="cuda")[::2]
    elif case == "weight_size":
        weight = torch.ones(64, device="cuda")
    elif case == "zero_hidden":
        input_tensor = torch.empty((2, 0), device="cuda")
        residual = torch.empty_like(input_tensor)
        weight = torch.empty(0, device="cuda")
    elif case == "too_wide":
        input_tensor = torch.empty((2, 8193), device="cuda")
        residual = torch.empty_like(input_tensor)
        weight = torch.ones(8193, device="cuda")
    elif case == "requires_grad":
        input_tensor.requires_grad_()

    with pytest.raises(RuntimeError):
        fused_add_rms_norm_triton(
            input_tensor,
            residual,
            weight,
        )


@pytest.mark.parametrize(
    "epsilon",
    [0.0, -1e-6, float("nan"), float("inf"), 1e100, 1e-100],
)
def test_invalid_epsilon(epsilon):
    input_tensor = torch.randn((2, 128), device="cuda")
    weight = torch.ones(128, device="cuda")

    with pytest.raises(RuntimeError, match="epsilon"):
        rms_norm_triton(
            input_tensor,
            weight,
            epsilon=epsilon,
        )


def test_invalid_num_warps():
    input_tensor = torch.randn((2, 128), device="cuda")
    weight = torch.ones(128, device="cuda")

    with pytest.raises(RuntimeError, match="num_warps"):
        rms_norm_triton(
            input_tensor,
            weight,
            num_warps=3,
        )