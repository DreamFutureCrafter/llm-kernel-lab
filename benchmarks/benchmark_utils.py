from __future__ import annotations

import json
import math
import platform
import statistics

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from datetime import timezone
from pathlib import Path
from typing import Any

import torch

@dataclass(frozen=True)
class TimingStats:
    samples_ms: tuple[float, ...]
    @property                                   #最小值
    def minimum_ms(self) -> float:
        return min(self.samples_ms)
    @property
    def maximum_ms(self) -> float:
        return max(self.samples_ms)
    @property                                   #平均值
    def mean_ms(self) -> float:
        return statistics.fmean(self.samples_ms)
    @property                                    #中位数
    def median_ms(self) -> float:
        return statistics.median(self.samples_ms)
    @property                                   #标准差
    def standard_deviation_ms(self) -> float:
        if len(self.samples_ms) == 1:
            return 0.0
        return statistics.pstdev(self.samples_ms)
    @property                                    #变异系数
    def coefficient_of_variation(self)->float:
        if self.mean_ms == 0.0:
            return 0.0
        return (self.standard_deviation_ms / self.mean_ms)
    @property                                       #P90分位
    def p90_ms(self)->float:
        return percentile(self.samples_ms, 0.9,)

    def to_dict(self)->dict[str, Any]:
        return {
            "samples_ms": list(self.samples_ms),
            "minimum_ms": self.minimum_ms,
            "maximum_ms": self.maximum_ms,
            "mean_ms": self.mean_ms,
            "median_ms": self.median_ms,
            "p90_ms": self.p90_ms,
            "standard_deviation_ms": (
                self.standard_deviation_ms
            ),
            "coefficient_of_variation": (
                self.coefficient_of_variation
            ),
        }

def percentile(values: tuple[float, ...], quantile: float)->float:
    if not values:
        raise ValueError("values must not be empty. ")
    if not 0.0 <= quantile <= 1.0:
        raise ValueError("quantile must be between 0 and 1")

    sorted_values = sorted(values)
    position = (len(sorted_values) - 1) * quantile

    lower_index = math.floor(position)
    upper_index = math.ceil(position)

    if lower_index == upper_index:
        return sorted_values[lower_index]
    
    interpolation_weight = position - lower_index

    lower_value = sorted_values[lower_index]
    upper_value = sorted_values[upper_index]

    return (lower_value + (upper_value - lower_value) * interpolation_weight)

def benchmark_cuda_callable(function:Callable[[], torch.Tensor], *, warmup_iterations:int=20, samples: int=30, iterations_per_sample: int=100)->TimingStats:
    """
    gpu timer
    """
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this benchmark")
    if warmup_iterations < 0:
        raise ValueError( "warmup_iterations must not be negative")
    if samples <= 0:
        raise ValueError("samples must be positive")

    if iterations_per_sample <= 0:
        raise ValueError("iterations_per_sample must be positive")

    elapsed_samples: list[float] = []

    with torch.inference_mode():
        for _ in range(warmup_iterations):
            function()
        torch.cuda.synchronize()
        stream = torch.cuda.current_stream()

        for _ in range(samples):
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record(stream)

            for _ in range(iterations_per_sample):
                output = function()

            end_event.record(stream)

            end_event.synchronize()

            elapsed_ms = (start_event.elapsed_time(end_event)/iterations_per_sample)
            elapsed_samples.append(elapsed_ms)
            del output #释放显存
    return TimingStats(samples_ms=tuple(elapsed_samples))

def effective_bandwidth_gbps(num_bytes: int, elapsed_ms: float)->float:
    if num_bytes < 0:
        raise ValueError("num_bytes must not be negative")
    if elapsed_ms <= 0.0:
        raise ValueError("elapsed_ms must be positive")

    elapsed_seconds = (elapsed_ms / 1000.0)

    return (num_bytes/ elapsed_seconds/ 1_000_000_000)

def collect_environment_metadata()->dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to collect GPU metadata")
    device_id = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(device_id)

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "pytorch_version": torch.__version__,
        "pytorch_cuda_version": torch.version.cuda,
        "device_id": device_id,
        "device_name": properties.name,
        "compute_capability": (f"{properties.major}."f"{properties.minor}"),
        "total_memory_bytes": (properties.total_memory),
        "multiprocessor_count": (properties.multi_processor_count),
    }

def save_json(payload: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True,exist_ok=True,)
    with output_path.open("w",encoding="utf-8",) as output_file:
        json.dump(payload, output_file, indent=2, ensure_ascii=False)
        output_file.write("\n")