"""Command-line interface for vramdoc."""

from __future__ import annotations

import json
import sys

import click

from vramdoc import __version__
from vramdoc.render import (
    make_console,
    render_benchmark,
    render_diagnosis,
    render_scan,
    render_scan_all,
    render_watch,
)
from vramdoc.scanner import scan_all_gpus, scan_gpu
from vramdoc.watcher import watch_gpu

_PRESET_NAMES = ["resnet50", "vit_b_16", "gpt2_small", "mlp_heavy"]


def _configure_stdio() -> None:
    """Prevent UnicodeEncodeError on Windows GBK consoles."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


@click.group()
def main() -> None:
    """vramdoc — VRAM Doctor for 8GB-16GB PyTorch users."""
    _configure_stdio()


@main.command()
def version() -> None:
    """Print vramdoc version."""
    click.echo(f"vramdoc {__version__}")


@main.command()
@click.option("--device", default=0, show_default=True, type=int, help="CUDA GPU index.")
@click.option("--all", "scan_all", is_flag=True, help="Scan all visible GPUs (multi-GPU servers).")
@click.option("--cmd", "show_cmd", is_flag=True, help="Show process user and command line.")
@click.option("--top", default=15, show_default=True, type=int, help="Max processes to display.")
@click.option("--json", "as_json", is_flag=True, help="Emit raw JSON report.")
def scan(device: int, scan_all: bool, show_cmd: bool, top: int, as_json: bool) -> None:
    """Inspect real per-process VRAM usage, zombie holders, and VRAM assassins."""
    if scan_all:
        reports = scan_all_gpus()
        if as_json:
            click.echo(json.dumps([r.to_dict() for r in reports], indent=2, ensure_ascii=False))
            return
        render_scan_all(reports, make_console(), top=top, show_cmd=show_cmd)
        return

    report = scan_gpu(device_index=device)
    if as_json:
        click.echo(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        return
    render_scan(report, make_console(), top=top, show_cmd=show_cmd)


@main.command()
@click.option("--device", default=0, show_default=True, type=int, help="CUDA GPU index.")
@click.option("--duration", default=10.0, show_default=True, type=float, help="Watch window in seconds.")
@click.option("--interval", default=0.5, show_default=True, type=float, help="Sampling interval in seconds.")
@click.option("--pid", default=None, type=int, help="Optional target process PID to monitor.")
@click.option("--json", "as_json", is_flag=True, help="Emit raw JSON report.")
def watch(device: int, duration: float, interval: float, pid: int | None, as_json: bool) -> None:
    """Monitor live GPU/CPU telemetry to catch throttling, starvation, leaks, or noisy neighbors."""
    report = watch_gpu(device_index=device, duration=duration, interval=interval, pid=pid)
    if as_json:
        click.echo(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        return
    render_watch(report, make_console())


@main.command()
@click.option("--device", default=0, show_default=True, type=int, help="CUDA GPU index.")
@click.option("--quick", is_flag=True, help="Run smaller fast micro-benchmarks.")
@click.option("--no-cache", is_flag=True, help="Do not write ~/.vramdoc/hardware_profile.json.")
@click.option("--json", "as_json", is_flag=True, help="Emit raw JSON report.")
def bench(device: int, quick: bool, no_cache: bool, as_json: bool) -> None:
    """Measure real GEMM TFLOPS, VRAM bandwidth, PCIe H2D speed, and Roofline Ridge Points."""
    from vramdoc.benchmark import run_benchmark

    result = run_benchmark(device_index=device, quick=quick, save_cache=not no_cache)
    if as_json:
        click.echo(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
        return
    render_benchmark(result, make_console())


@main.command()
@click.option(
    "--preset",
    type=click.Choice(_PRESET_NAMES, case_sensitive=False),
    default=None,
    help="Built-in offline PyTorch model preset.",
)
@click.option(
    "--target",
    default=None,
    help="Custom model factory formatted as path/to/file.py:func_name returning FitSpec.",
)
@click.option("--device", default=0, show_default=True, type=int, help="CUDA GPU index.")
@click.option("--target-batch", default=32, show_default=True, type=int, help="Desired effective batch size.")
@click.option("--max-batch", default=128, show_default=True, type=int, help="Upper bound for batch search.")
@click.option("--headroom", default=512.0, show_default=True, type=float, help="Safety VRAM margin in MiB.")
@click.option("--with-bench", is_flag=True, help="Force fresh hardware micro-benchmark.")
@click.option("--json", "as_json", is_flag=True, help="Emit raw JSON report.")
def fit(
    preset: str | None,
    target: str | None,
    device: int,
    target_batch: int,
    max_batch: int,
    headroom: float,
    with_bench: bool,
    as_json: bool,
) -> None:
    """Profile PyTorch VRAM anatomy, find safe batch sizes, and suggest fixes."""
    if bool(preset) == bool(target):
        raise click.UsageError("Provide exactly one of --preset or --target.")

    from vramdoc.presets import get_preset, load_custom_target
    from vramdoc.profiler import diagnose

    spec = get_preset(preset) if preset else load_custom_target(target or "")
    report = diagnose(
        spec,
        device_index=device,
        target_effective_batch=target_batch,
        max_batch_size=max_batch,
        headroom_mb=headroom,
        with_bench=with_bench,
    )
    if as_json:
        click.echo(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        return
    render_diagnosis(report, make_console())


if __name__ == "__main__":
    main()
