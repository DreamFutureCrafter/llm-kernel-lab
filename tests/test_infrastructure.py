import pytest
import torch

from benchmarks.benchmark_utils import benchmark_cuda_callable,effective_bandwidth_gbps
from llm_kernel_lab.validation import assert_tensors_close, tensor_error_metrics
from benchmarks.benchmark_utils import percentile
from benchmarks.benchmark_utils import TimingStats

def test_tensor_error_metrics_for_exact_match()->None:
    expected = torch.tensor(
        [1.0, 2.0, 3.0],
        device="cuda",
        dtype=torch.float32,
    )

    actual = expected.clone()

    metrics = tensor_error_metrics(
        actual,
        expected,
    )

    assert metrics.max_absolute_error == 0.0
    assert metrics.mean_absolute_error == 0.0
    assert metrics.max_relative_error == 0.0

def test_assert_tensors_close_accepts_small_error() -> None:
    expected = torch.tensor(
        [1.0, 2.0, 3.0],
        device="cuda",
        dtype=torch.float32,
    )

    actual = expected + 1e-7

    assert_tensors_close(
        actual,
        expected,
    )

def test_assert_tensors_close_rejects_wrong_shape() -> None:
    actual = torch.zeros(
        4,
        device="cuda",
    )

    expected = torch.zeros(
        5,
        device="cuda",
    )

    with pytest.raises(
        AssertionError,
        match="shape mismatch",
    ):
        assert_tensors_close(
            actual,
            expected,
        )

def test_assert_tensors_close_rejects_large_error() -> None:
    expected = torch.ones(
        8,
        device="cuda",
        dtype=torch.float32,
    )

    actual = expected + 1.0

    with pytest.raises(AssertionError):
        assert_tensors_close(actual,expected,)

def test_cuda_benchmark_returns_samples() -> None:
    input_a = torch.randn(
        1024,
        device="cuda",
    )

    input_b = torch.randn(
        1024,
        device="cuda",
    )

    timing = benchmark_cuda_callable(
        lambda: input_a + input_b,
        warmup_iterations=2,
        samples=3,
        iterations_per_sample=10,
    )

    assert len(timing.samples_ms) == 3
    assert timing.minimum_ms >= 0.0
    assert timing.median_ms >= 0.0
    assert timing.p90_ms >= timing.minimum_ms


def test_effective_bandwidth_calculation() -> None:
    bandwidth = effective_bandwidth_gbps(
        num_bytes=12_000_000_000,
        elapsed_ms=1000.0,
    )

    assert bandwidth == pytest.approx(12.0)

def test_timing_stats_to_dict() -> None:
    timing = TimingStats(
        samples_ms=(
            1.0,
            2.0,
            3.0,
        )
    )

    payload = timing.to_dict()

    assert payload["minimum_ms"] == 1.0
    assert payload["maximum_ms"] == 3.0
    assert payload["mean_ms"] == 2.0
    assert payload["median_ms"] == 2.0
    assert payload["p90_ms"] == pytest.approx(2.8)
    assert len(payload["samples_ms"]) == 3


def test_percentile_boundaries() -> None:
    values = (
        1.0,
        2.0,
        3.0,
        4.0,
    )

    assert percentile(values, 0.0) == 1.0
    assert percentile(values, 1.0) == 4.0

    with pytest.raises(
        ValueError,
        match="between 0 and 1",
    ):
        percentile(
            values,
            1.1,
        )