import pytest
import torch
import torch.nn.functional as functional

from llm_kernel_lab import rms_norm_reference
from llm_kernel_lab import stable_softmax_reference
from llm_kernel_lab.validation import assert_tensors_close

@pytest.mark.parametrize(
    "shape",
    [
        (2,17),
        (4,128),
        (3,257),
        (2,1025),
    ],
)

def test_stable_softmax_reference(shape: tuple[int, int]):
    torch.manual_seed(42)
    input_tensor = torch.randn(shape, device="cuda", dtype=torch.float32)
    expected = torch.softmax(input_tensor, dim=-1)

    actual = stable_softmax_reference(input_tensor)
    torch.testing.assert_close(actual, expected, rtol = 1e-5, atol = 1e-6)

@pytest.mark.parametrize(
    "shape",
    [
        (2,17),
        (4,128),
        (3,768),
        (2,4096),
    ],
)

def test_rms_norm_reference(shape: tuple[int, int]):
    torch.manual_seed(42)
    hidden_size = shape[-1]
    input_tensor = torch.randn(shape, device="cuda", dtype=torch.float32)

    weight = torch.randn(hidden_size, device="cuda", dtype=torch.float32)

    epsilon = 1e-6

    expected = functional.rms_norm(input_tensor, normalized_shape=(hidden_size,), weight=weight, eps=epsilon)

    actual = rms_norm_reference(input_tensor, weight, epsilon)
    assert_tensors_close(actual, expected)

def  test_rms_norm_rejects_wrong_weight_size():
    input_tensor = torch.randn(2, 128, device="cuda")
    wrong_weight = torch.randn(64, device="cuda")

    with pytest.raises(ValueError, match="weight size must equal input hidden size"):
        rms_norm_reference(input_tensor, wrong_weight)

