"""vramdoc — VRAM Doctor for 8GB-16GB PyTorch users and shared GPU servers."""

from __future__ import annotations

from typing import Any

from vramdoc.i18n import detect_lang
from vramdoc.scanner import (
    GpuDeviceInfo,
    ProcessGroup,
    ProcessVramInfo,
    ScanReport,
    group_processes,
    scan_all_gpus,
    scan_gpu,
)
from vramdoc.watcher import HostContender, SlowdownFinding, WatchReport, WatchSample, watch_gpu

__version__ = "0.2.0"

_LAZY_BENCH = {"HardwareBenchmark", "PrecisionBench", "run_benchmark"}
_LAZY_PROF = {
    "DiagnosisReport",
    "FitSpec",
    "LayerHotspot",
    "MemoryAnatomy",
    "Prescription",
    "RecipeResult",
    "diagnose",
    "find_max_batch",
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_BENCH:
        from vramdoc import benchmark

        return getattr(benchmark, name)
    if name in _LAZY_PROF:
        from vramdoc import profiler

        return getattr(profiler, name)
    raise AttributeError(f"module 'vramdoc' has no attribute {name!r}")


__all__ = [
    "__version__",
    "DiagnosisReport",
    "FitSpec",
    "GpuDeviceInfo",
    "HardwareBenchmark",
    "HostContender",
    "LayerHotspot",
    "MemoryAnatomy",
    "PrecisionBench",
    "Prescription",
    "ProcessGroup",
    "ProcessVramInfo",
    "RecipeResult",
    "ScanReport",
    "SlowdownFinding",
    "WatchReport",
    "WatchSample",
    "detect_lang",
    "diagnose",
    "find_max_batch",
    "group_processes",
    "run_benchmark",
    "scan_all_gpus",
    "scan_gpu",
    "watch_gpu",
]
