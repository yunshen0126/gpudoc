"""vramdoc — VRAM Doctor for 8GB-16GB PyTorch users, shared GPU servers, and AI Agents."""

from __future__ import annotations

from typing import Any

from vramdoc.booster import CleanAction, CleanReport, boost_context, clean_vram
from vramdoc.estimator import CanIRunReport, ModelArchSpec, ScenarioEstimate, estimate_can_i_run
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

__version__ = "0.3.0"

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
_LAZY_EXPORT = {"export_bench_svg", "export_can_i_run_svg", "export_fit_svg"}
_LAZY_RUN = {"RunReport", "run_monitored"}


def __getattr__(name: str) -> Any:
    if name in _LAZY_BENCH:
        from vramdoc import benchmark

        return getattr(benchmark, name)
    if name in _LAZY_PROF:
        from vramdoc import profiler

        return getattr(profiler, name)
    if name in _LAZY_EXPORT:
        from vramdoc import exporter

        return getattr(exporter, name)
    if name in _LAZY_RUN:
        from vramdoc import runner

        return getattr(runner, name)
    raise AttributeError(f"module 'vramdoc' has no attribute {name!r}")


__all__ = [
    "__version__",
    "CanIRunReport",
    "CleanAction",
    "CleanReport",
    "DiagnosisReport",
    "FitSpec",
    "GpuDeviceInfo",
    "HardwareBenchmark",
    "HostContender",
    "LayerHotspot",
    "MemoryAnatomy",
    "ModelArchSpec",
    "PrecisionBench",
    "Prescription",
    "ProcessGroup",
    "ProcessVramInfo",
    "RecipeResult",
    "RunReport",
    "ScanReport",
    "ScenarioEstimate",
    "SlowdownFinding",
    "WatchReport",
    "WatchSample",
    "boost_context",
    "clean_vram",
    "detect_lang",
    "diagnose",
    "estimate_can_i_run",
    "export_bench_svg",
    "export_can_i_run_svg",
    "export_fit_svg",
    "find_max_batch",
    "group_processes",
    "run_benchmark",
    "run_monitored",
    "scan_all_gpus",
    "scan_gpu",
    "watch_gpu",
]
