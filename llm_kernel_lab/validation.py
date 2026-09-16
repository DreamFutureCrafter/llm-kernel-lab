from dataclasses import dataclass

import torch

@dataclass(frozen=True)
class Tolerance:
    rtol: float
    atol: float

@dataclass(frozen=True)
class ErrorMetrics:
    max_absolute_error: float
    mean_absolute_error: float
    max_relative_error: float

_TOLERANCES = {
    torch.float32: Tolerance(rtol=1e-5, atol=1e-6),
    torch.float16: Tolerance(rtol=1e-3, atol=1e-3),
    torch.bfloat16: Tolerance(rtol=2e-2, atol=2e-2),
}

def tolerance_for_dtype(dtype: torch.dtype):
    try:
        return _TOLERANCES[dtype]
    except KeyError as error:
        raise ValueError(f"no default tolerance configured for {dtype}") from error

@torch.no_grad()    #在函数执行期间禁用梯度追踪,计算误差的场景下不需要梯度
def tensor_error_metrics(actual: torch.Tensor, expected: torch.Tensor)->ErrorMetrics:
    if actual.shape != expected.shape:
        raise ValueError("actual and expected must have the same shape.")
    if actual.numel() == 0:
        return ErrorMetrics(
            max_absolute_error=0.0,
            mean_absolute_error=0.0,
            max_relative_error=0.0,
        )

    actual_float = actual.float()
    expected_float = expected.float()

    absolute_error = torch.abs(actual_float - expected_float)

    denominator = torch.clamp(torch.abs(expected_float), min=torch.finfo(torch.float32).tiny)

    relative_error = absolute_error/denominator

    return ErrorMetrics(
        max_absolute_error = absolute_error.max().item(),
        mean_absolute_error=absolute_error.mean().item(),
        max_relative_error=relative_error.max().item(),
    )

def assert_tensors_close(actual: torch.Tensor, expected: torch.Tensor, *, rtol: float|None = None, atol: float|None=None)->None:
    if actual.shape != expected.shape:
        raise AssertionError(
            "shape mismatch: "
            f"actual={tuple(actual.shape)}, "
            f"expected={tuple(expected.shape)}"
        )

    if actual.dtype != expected.dtype:
        raise AssertionError(
            "dtype mismatch: "
            f"actual={actual.dtype}, "
            f"expected={expected.dtype}"
        )

    if actual.device != expected.device:
        raise AssertionError(
            "device mismatch: "
            f"actual={actual.device}, "
            f"expected={expected.device}"
        )

    default_tolerance = tolerance_for_dtype(actual.dtype)

    effective_rtol = (default_tolerance.rtol if rtol is None else rtol) 
    effective_atol = (default_tolerance.atol if atol is None else atol)

    torch.testing.assert_close(actual, expected, rtol=effective_rtol, atol=effective_atol)
