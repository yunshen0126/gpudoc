"""gpudoc — VRAM Doctor for consumer GPUs to multi-GPU servers and AI Agents."""

from __future__ import annotations

from typing import Any

from gpudoc.booster import CleanAction, CleanReport, boost_context, clean_vram
from gpudoc.estimator import CanIRunReport, ModelArchSpec, ScenarioEstimate, estimate_can_i_run
from gpudoc.i18n import detect_lang
from gpudoc.scanner import (
    GpuDeviceInfo,
    ProcessGroup,
    ProcessVramInfo,
    ScanReport,
    group_processes,
    resolve_physical_device_index,
    scan_all_gpus,
    scan_gpu,
)
from gpudoc.watcher import HostContender, SlowdownFinding, WatchReport, WatchSample, watch_gpu

__version__ = "1.0.0"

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
_LAZY_FIX = {
    "CodeFix",
    "DirFixReport",
    "FixReport",
    "FixVerification",
    "analyze_and_patch_source",
    "fix_directory",
    "fix_script",
}
_LAZY_TRACE = {"TracePoint", "TraceReport", "render_trace_html", "run_trace"}
_LAZY_SHIELD = {"ShieldEvent", "ShieldReport", "run_shielded", "send_webhook_notification"}
_LAZY_LAUNCH = {"EngineLaunchPlan", "LaunchPlanReport", "build_launch_plan", "execute_launch_plan"}
_LAZY_SERVE = {"create_server", "serve_dashboard"}


def __getattr__(name: str) -> Any:
    if name in _LAZY_BENCH:
        from gpudoc import benchmark

        return getattr(benchmark, name)
    if name in _LAZY_PROF:
        from gpudoc import profiler

        return getattr(profiler, name)
    if name in _LAZY_EXPORT:
        from gpudoc import exporter

        return getattr(exporter, name)
    if name in _LAZY_RUN:
        from gpudoc import runner

        return getattr(runner, name)
    if name in _LAZY_FIX:
        from gpudoc import fixer

        return getattr(fixer, name)
    if name in _LAZY_TRACE:
        from gpudoc import tracer

        return getattr(tracer, name)
    if name in _LAZY_SHIELD:
        from gpudoc import shield

        return getattr(shield, name)
    if name in _LAZY_LAUNCH:
        from gpudoc import launcher

        return getattr(launcher, name)
    if name in _LAZY_SERVE:
        from gpudoc import server

        return getattr(server, name)
    raise AttributeError(f"module 'gpudoc' has no attribute {name!r}")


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
    "resolve_physical_device_index",
    "run_benchmark",
    "run_monitored",
    "scan_all_gpus",
    "scan_gpu",
    "watch_gpu",
    # Core v1.0.0 exports
    "CodeFix",
    "DirFixReport",
    "EngineLaunchPlan",
    "FixReport",
    "FixVerification",
    "LaunchPlanReport",
    "ShieldEvent",
    "ShieldReport",
    "TracePoint",
    "TraceReport",
    "analyze_and_patch_source",
    "build_launch_plan",
    "create_server",
    "execute_launch_plan",
    "fix_directory",
    "fix_script",
    "render_trace_html",
    "run_shielded",
    "run_trace",
    "send_webhook_notification",
    "serve_dashboard",
]
