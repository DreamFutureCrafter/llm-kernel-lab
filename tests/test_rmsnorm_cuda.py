import pytest
import torch
import torch.nn.functional as functional

from llm_kernel_lab import rms_norm_block,rms_norm_reference,rms_norm_warp
from llm_kernel_lab.validation import assert_tensors_close


IMPLEMENTATIONS = [
    pytest.param(rms_norm_block, id="block"),
    pytest.param(rms_norm_warp, id="warp"),
]


@pytest.mark.parametrize("implementation",IMPLEMENTATIONS,)
@pytest.mark.parametrize(
    "shape",
    [
        (17,),
        (2, 17),
        (4, 128),
        (3, 257),
        (2, 1024),
        (2, 4096),
        (4096, 32),
        (2, 3, 768),
    ],
)
def test_matches_reference(implementation, shape: tuple[int, ...],) -> None:
    torch.manual_seed(42)
    hidden_size = shape[-1]
    input_tensor = torch.randn(shape,device="cuda",dtype=torch.float32)
    weight = torch.randn(hidden_size,device="cuda",dtype=torch.float32)

    actual = implementation(input_tensor, weight, epsilon=1e-6)
    reference = rms_norm_reference(input_tensor, weight, epsilon=1e-6)
    pytorch_output = functional.rms_norm(
        input_tensor,
        normalized_shape=(hidden_size,),
        weight=weight,
        eps=1e-6,
    )

    assert_tensors_close(
        actual,
        reference,
        rtol=1e-5,
        atol=1e-6,
    )

    assert_tensors_close(
        actual,
        pytorch_output,
        rtol=1e-5,
        atol=1e-6,
    )


@pytest.mark.parametrize("implementation",IMPLEMENTATIONS,)
def test_zero_input_is_finite(implementation) -> None:
    input_tensor = torch.zeros((4, 128),device="cuda")
    weight = torch.randn(128,device="cuda")
    actual = implementation(input_tensor,weight)

    assert torch.isfinite(actual).all()
    assert_tensors_close(actual,torch.zeros_like(input_tensor))

@pytest.mark.parametrize("implementation",IMPLEMENTATIONS,)
def test_zero_rows(implementation) -> None:
    input_tensor = torch.empty((0, 128),device="cuda")
    weight = torch.ones(128,device="cuda")
    output = implementation(input_tensor,weight)

    assert output.shape == input_tensor.shape
    assert output.numel() == 0

@pytest.mark.parametrize("implementation",IMPLEMENTATIONS,)
def test_uses_current_stream(implementation) -> None:
    stream = torch.cuda.Stream()

    with torch.cuda.stream(stream):
        input_tensor = torch.randn((128, 257),device="cuda")
        weight = torch.randn(257,device="cuda")
        actual = implementation(input_tensor, weight,)
        expected = functional.rms_norm(
            input_tensor,
            normalized_shape=(257,),
            weight=weight,
            eps=1e-6,
        )

    stream.synchronize()

    assert_tensors_close(
        actual,
        expected,
        rtol=1e-5,
        atol=1e-6,
    )

@pytest.mark.parametrize("implementation",IMPLEMENTATIONS,)
def test_rejects_wrong_weight_size(implementation) -> None:
    input_tensor = torch.randn((2, 128),device="cuda",)
    weight = torch.randn(64,device="cuda")

    with pytest.raises(
        RuntimeError,
        match="weight size must equal input hidden size",
    ):
        implementation(input_tensor, weight)

@pytest.mark.parametrize("implementation",IMPLEMENTATIONS,)
def test_rejects_cpu_input(implementation) -> None:
    input_tensor = torch.randn((2, 128))
    weight = torch.randn(128,device="cuda")

    with pytest.raises(
        RuntimeError,
        match="input_tensor must be a CUDA tensor",
    ):
        implementation(input_tensor,weight,)

@pytest.mark.parametrize("implementation",IMPLEMENTATIONS,)
def test_rejects_float16_for_now(implementation,) -> None:
    input_tensor = torch.randn(
        (2, 128),
        device="cuda",
        dtype=torch.float16,
    )
    weight = torch.randn(
        128,
        device="cuda",
        dtype=torch.float32,
    )

    with pytest.raises(
        RuntimeError,
        match="input_tensor must use torch.float32",
    ):
        implementation(input_tensor,weight,)

@pytest.mark.parametrize("implementation",IMPLEMENTATIONS,)
def test_rejects_noncontiguous_input(implementation,) -> None:
    input_tensor = torch.randn(
        (128, 4),
        device="cuda",
    ).transpose(0, 1)
    weight = torch.randn(
        128,
        device="cuda",
    )

    assert not input_tensor.is_contiguous()

    with pytest.raises(
        RuntimeError,
        match="input_tensor must be contiguous",
    ):
        implementation(input_tensor,weight,)

@pytest.mark.parametrize("implementation",IMPLEMENTATIONS,)
def test_rejects_zero_hidden_size(implementation,) -> None:
    input_tensor = torch.empty((2, 0),device="cuda",)
    weight = torch.empty(0,device="cuda",)

    with pytest.raises(
        RuntimeError,
        match="hidden size must be positive",
    ):
        implementation(input_tensor,weight,)

@pytest.mark.parametrize("implementation",IMPLEMENTATIONS,)
@pytest.mark.parametrize(
    "epsilon",
    [
        0.0,
        -1e-6,
        float("nan"),
        float("inf"),
    ],
)
def test_rejects_invalid_epsilon(implementation,epsilon: float,) -> None:
    input_tensor = torch.randn((2, 128),device="cuda",)
    weight = torch.ones(128,device="cuda",)

    with pytest.raises(
        RuntimeError,
        match="epsilon must be finite and positive",
    ):
        implementation(input_tensor,weight,epsilon,)