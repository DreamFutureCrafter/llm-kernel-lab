from collections.abc import Callable

import pytest
import torch

from llm_kernel_lab import rowwise_softmax_auto
from llm_kernel_lab import rowwise_softmax_triton
from llm_kernel_lab import stable_softmax_reference
from llm_kernel_lab.validation import assert_tensors_close


SoftmaxImplementation = Callable[
    [torch.Tensor],
    torch.Tensor,
]


IMPLEMENTATIONS = [
    pytest.param(
        rowwise_softmax_auto,
        id="cuda_auto",
    ),
    pytest.param(
        rowwise_softmax_triton,
        id="triton",
    ),
]


@pytest.mark.parametrize(
    "implementation",
    IMPLEMENTATIONS,
)
@pytest.mark.parametrize(
    "shape",
    [
        (1,),
        (17,),
        (2, 31),
        (2, 32),
        (2, 33),
        (4, 128),
        (3, 257),
        (2, 511),
        (2, 512),
        (2, 513),
        (2, 768),
        (2, 1024),
        (1, 4096),
        (2, 3, 33),
    ],
)
def test_softmax_implementation_matches_reference(
    implementation: SoftmaxImplementation,
    shape: tuple[int, ...],
) -> None:
    torch.manual_seed(42)

    input_tensor = torch.randn(
        shape,
        device="cuda",
        dtype=torch.float32,
    )

    expected = stable_softmax_reference(
        input_tensor
    )

    actual = implementation(
        input_tensor
    )

    assert_tensors_close(
        actual,
        expected,
        rtol=1e-5,
        atol=1e-6,
    )


@pytest.mark.parametrize(
    "implementation",
    IMPLEMENTATIONS,
)
def test_softmax_implementation_is_numerically_stable(
    implementation: SoftmaxImplementation,
) -> None:
    input_tensor = torch.tensor(
        [
            [1000.0, 1001.0, 999.0],
            [-1000.0, -1001.0, -999.0],
        ],
        device="cuda",
        dtype=torch.float32,
    )

    expected = stable_softmax_reference(
        input_tensor
    )

    actual = implementation(
        input_tensor
    )

    assert torch.isfinite(actual).all()

    assert_tensors_close(
        actual,
        expected,
        rtol=1e-5,
        atol=1e-6,
    )


@pytest.mark.parametrize(
    "implementation",
    IMPLEMENTATIONS,
)
def test_softmax_implementation_probability_properties(
    implementation: SoftmaxImplementation,
) -> None:
    torch.manual_seed(42)

    input_tensor = torch.randn(
        (4096, 128),
        device="cuda",
        dtype=torch.float32,
    )

    output_tensor = implementation(
        input_tensor
    )

    row_sums = output_tensor.sum(
        dim=-1
    )

    torch.testing.assert_close(
        row_sums,
        torch.ones_like(row_sums),
        rtol=1e-5,
        atol=1e-5,
    )

    assert torch.all(
        output_tensor >= 0.0
    )

    assert torch.all(
        output_tensor <= 1.0
    )


@pytest.mark.parametrize(
    "implementation",
    IMPLEMENTATIONS,
)
@pytest.mark.parametrize(
    "shape",
    [
        (0, 17),
        (2, 0),
    ],
)
def test_softmax_implementation_supports_empty_tensor(
    implementation: SoftmaxImplementation,
    shape: tuple[int, ...],
) -> None:
    input_tensor = torch.empty(
        shape,
        device="cuda",
        dtype=torch.float32,
    )

    output_tensor = implementation(
        input_tensor
    )

    assert output_tensor.shape == input_tensor.shape
    assert output_tensor.dtype == input_tensor.dtype
    assert output_tensor.device == input_tensor.device
    assert output_tensor.numel() == 0


@pytest.mark.parametrize(
    "implementation",
    IMPLEMENTATIONS,
)
def test_softmax_implementation_uses_current_stream(
    implementation: SoftmaxImplementation,
) -> None:
    stream = torch.cuda.Stream()

    with torch.cuda.stream(stream):
        input_tensor = torch.randn(
            (4096, 128),
            device="cuda",
            dtype=torch.float32,
        )

        actual = implementation(
            input_tensor
        )

        expected = torch.softmax(
            input_tensor,
            dim=-1,
        )

    stream.synchronize()

    assert_tensors_close(
        actual,
        expected,
        rtol=1e-5,
        atol=1e-6,
    )


@pytest.mark.parametrize(
    "implementation",
    IMPLEMENTATIONS,
)
def test_softmax_implementation_rejects_cpu_tensor(
    implementation: SoftmaxImplementation,
) -> None:
    input_tensor = torch.randn(
        (2, 17),
        dtype=torch.float32,
    )

    with pytest.raises(
        RuntimeError,
        match="input_tensor must be a CUDA tensor",
    ):
        implementation(
            input_tensor
        )


@pytest.mark.parametrize(
    "implementation",
    IMPLEMENTATIONS,
)
def test_softmax_implementation_rejects_float16(
    implementation: SoftmaxImplementation,
) -> None:
    input_tensor = torch.randn(
        (2, 17),
        device="cuda",
        dtype=torch.float16,
    )

    with pytest.raises(
        RuntimeError,
        match="input_tensor must use torch.float32",
    ):
        implementation(
            input_tensor
        )


@pytest.mark.parametrize(
    "implementation",
    IMPLEMENTATIONS,
)
def test_softmax_implementation_rejects_noncontiguous(
    implementation: SoftmaxImplementation,
) -> None:
    input_tensor = torch.randn(
        (17, 5),
        device="cuda",
        dtype=torch.float32,
    ).transpose(0, 1)

    assert not input_tensor.is_contiguous()

    with pytest.raises(
        RuntimeError,
        match="input_tensor must be contiguous",
    ):
        implementation(
            input_tensor
        )


@pytest.mark.parametrize(
    "implementation",
    IMPLEMENTATIONS,
)
def test_softmax_implementation_rejects_scalar(
    implementation: SoftmaxImplementation,
) -> None:
    input_tensor = torch.tensor(
        1.0,
        device="cuda",
        dtype=torch.float32,
    )

    with pytest.raises(
        RuntimeError,
        match="input_tensor must have at least one dimension",
    ):
        implementation(
            input_tensor
        )


def test_triton_softmax_rejects_excessive_columns() -> None:
    input_tensor = torch.empty(
        (1, 65_537),
        device="cuda",
        dtype=torch.float32,
    )

    with pytest.raises(
        RuntimeError,
        match="supports at most 65536 columns",
    ):
        rowwise_softmax_triton(
            input_tensor
        )