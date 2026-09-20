import pytest
import torch
from llm_kernel_lab import rowwise_softmax_block
from llm_kernel_lab import stable_softmax_reference
from llm_kernel_lab.validation import assert_tensors_close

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
        (2, 1024),
        (2, 1025),
        (1, 4096),
        (2, 3, 257),
    ],
)

def test_rowwise_softmax_block_matches_reference(shape: tuple[int, ...],) -> None:      #各种形状张量
    torch.manual_seed(42)
    input_tensor = torch.randn(shape, device="cuda",dtype=torch.float32,)
    expected = stable_softmax_reference(input_tensor)
    actual = rowwise_softmax_block(input_tensor)

    assert_tensors_close(actual,expected,rtol=1e-5,atol=1e-6,)


def test_rowwise_softmax_block_is_numerically_stable() -> None:     #极端值
    input_tensor = torch.tensor(
        [
            [1000.0, 1001.0, 999.0],
            [-1000.0, -1001.0, -999.0],
        ],
        device="cuda",
        dtype=torch.float32,
    )

    expected = stable_softmax_reference(input_tensor)
    actual = rowwise_softmax_block(input_tensor)
    assert torch.isfinite(actual).all()
    assert_tensors_close(actual,expected,rtol=1e-5,atol=1e-6,)


def test_rowwise_softmax_block_handles_equal_values() -> None:      #整行所有制都相等
    input_tensor = torch.full(
        (8, 257),
        fill_value=1000.0,
        device="cuda",
        dtype=torch.float32,
    )

    expected = torch.softmax(input_tensor,dim=-1)

    actual = rowwise_softmax_block(input_tensor)

    assert_tensors_close(
        actual,
        expected,
        rtol=1e-5,
        atol=1e-6,
    )


def test_rowwise_softmax_block_probability_properties() -> None:        #概率行和是否为1，归一化后的元素是否在0，1区间
    torch.manual_seed(42)

    input_tensor = torch.randn(
        (128, 1025),
        device="cuda",
        dtype=torch.float32,
    )

    output_tensor = rowwise_softmax_block(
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
    "shape",
    [
        (0, 17),
        (2, 0),
    ],
)
def test_rowwise_softmax_block_supports_empty_tensor(shape: tuple[int, ...]) -> None:   #空张量
    input_tensor = torch.empty(
        shape,
        device="cuda",
        dtype=torch.float32,
    )

    output_tensor = rowwise_softmax_block(
        input_tensor
    )

    assert output_tensor.shape == input_tensor.shape
    assert output_tensor.dtype == input_tensor.dtype
    assert output_tensor.device == input_tensor.device
    assert output_tensor.numel() == 0


def test_rowwise_softmax_block_uses_current_stream() -> None:   #工作流
    stream = torch.cuda.Stream()

    with torch.cuda.stream(stream):
        input_tensor = torch.randn(
            (128, 1024),
            device="cuda",
            dtype=torch.float32,
        )

        actual = rowwise_softmax_block(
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


def test_rowwise_softmax_block_rejects_cpu_tensor() -> None:    #张量位置
    input_tensor = torch.randn(
        (2, 17),
        dtype=torch.float32,
    )

    with pytest.raises(
        RuntimeError,
        match="input_tensor must be a CUDA tensor",
    ):
        rowwise_softmax_block(
            input_tensor
        )


def test_rowwise_softmax_block_rejects_float16() -> None:   #fp16
    input_tensor = torch.randn(
        (2, 17),
        device="cuda",
        dtype=torch.float16,
    )

    with pytest.raises(
        RuntimeError,
        match="input_tensor must use torch.float32",
    ):
        rowwise_softmax_block(
            input_tensor
        )


def test_rowwise_softmax_block_rejects_noncontiguous() -> None: #非连续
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
        rowwise_softmax_block(
            input_tensor
        )


def test_rowwise_softmax_block_rejects_scalar() -> None:    #0维标量
    input_tensor = torch.tensor(
        1.0,
        device="cuda",
        dtype=torch.float32,
    )

    with pytest.raises(
        RuntimeError,
        match="input_tensor must have at least one dimension",
    ):
        rowwise_softmax_block(
            input_tensor
        )