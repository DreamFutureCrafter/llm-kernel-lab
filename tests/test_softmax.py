import pytest
import torch

from llm_kernel_lab import rowwise_softmax
from llm_kernel_lab import stable_softmax_reference
from llm_kernel_lab.validation import assert_tensors_close

@pytest.mark.parametrize(
    "shape",
    [
        (1,),
        (17,),
        (2,17),
        (4,128),
        (3,257),
        (2,1025),
        (2,3,33),
    ],
)

def test_rowwise_softmax_matches_reference(shape: tuple[int, ...]):     #张量形状
    torch.manual_seed(42)
    input_tensor = torch.randn(
        shape,
        device="cuda",
        dtype=torch.float32,
    )

    expected = stable_softmax_reference(
        input_tensor
    )

    actual = rowwise_softmax(
        input_tensor
    )

    assert_tensors_close(
        actual,
        expected,
        rtol=1e-5,
        atol=1e-6,
    )

def test_rowwise_softmax_is_numerically_stable() -> None:       #极端值测试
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

    actual = rowwise_softmax(
        input_tensor
    )

    assert torch.isfinite(actual).all()

    assert_tensors_close(
        actual,
        expected,
        rtol=1e-5,
        atol=1e-6,
    )

def test_rowwise_softmax_probability_properties() -> None:      #验证行和是否为1，值是否在0~1区间
    torch.manual_seed(42)

    input_tensor = torch.randn(
        (32, 257),
        device="cuda",
        dtype=torch.float32,
    )

    output_tensor = rowwise_softmax(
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

    assert torch.all(output_tensor >= 0.0)
    assert torch.all(output_tensor <= 1.0)

@pytest.mark.parametrize(
    "shape",
    [
        (0, 17),
        (2, 0),
    ],
)

def test_rowwise_softmax_supports_empty_tensor(         #测试两种空张量
    shape: tuple[int, ...],
) -> None:
    input_tensor = torch.empty(
        shape,
        device="cuda",
        dtype=torch.float32,
    )

    output_tensor = rowwise_softmax(
        input_tensor
    )

    assert output_tensor.shape == input_tensor.shape
    assert output_tensor.dtype == input_tensor.dtype
    assert output_tensor.device == input_tensor.device
    assert output_tensor.numel() == 0


def test_rowwise_softmax_uses_current_stream() -> None:         #自定义流，行为验证
    stream = torch.cuda.Stream()

    with torch.cuda.stream(stream):
        input_tensor = torch.randn(
            (128, 1024),
            device="cuda",
            dtype=torch.float32,
        )

        actual = rowwise_softmax(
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


def test_rowwise_softmax_rejects_cpu_tensor() -> None:      #拒绝cpu张量
    input_tensor = torch.randn(
        (2, 17),
        dtype=torch.float32,
    )

    with pytest.raises(
        RuntimeError,
        match="input_tensor must be a CUDA tensor",
    ):
        rowwise_softmax(input_tensor)


def test_rowwise_softmax_rejects_float16() -> None:     #拒绝fp16
    input_tensor = torch.randn(
        (2, 17),
        device="cuda",
        dtype=torch.float16,
    )

    with pytest.raises(
        RuntimeError,
        match="input_tensor must use torch.float32",
    ):
        rowwise_softmax(input_tensor)


def test_rowwise_softmax_rejects_noncontiguous() -> None:   #拒绝非连续张量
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
        rowwise_softmax(input_tensor)


def test_rowwise_softmax_rejects_scalar() -> None:      #拒绝0维张量
    input_tensor = torch.tensor(
        1.0,
        device="cuda",
        dtype=torch.float32,
    )

    with pytest.raises(
        RuntimeError,
        match="input_tensor must have at least one dimension",
    ):
        rowwise_softmax(input_tensor)
