"""Command-line interface for vramdoc v0.2."""

from __future__ import annotations

import json
import sys
from typing import Optional

import click
from rich.live import Live

from vramdoc import __version__
from vramdoc.i18n import detect_lang, t
from vramdoc.render import (
    build_watch_live_panel,
    make_console,
    render_benchmark,
    render_diagnosis,
    render_scan,
    render_scan_all,
    render_watch,
)
from vramdoc.scanner import get_gpu_info, scan_all_gpus, scan_gpu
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


def _resolve_lang(ctx: click.Context, sub_lang: Optional[str]) -> str:
    root_lang = ctx.obj.get("lang") if isinstance(ctx.obj, dict) else None
    chosen = sub_lang if (sub_lang and sub_lang != "auto") else root_lang
    return detect_lang(None if chosen == "auto" else chosen)


def _run_watch_with_live(
    device: int,
    duration: float,
    interval: float,
    pid: Optional[int],
    lang: str,
    as_json: bool,
):
    console = make_console()
    use_live = (not as_json) and console.is_terminal
    if not use_live:
        return watch_gpu(device_index=device, duration=duration, interval=interval, pid=pid)

    info = get_gpu_info(device_index=device)
    initial = build_watch_live_panel(info.name, info.total_mb, [], duration=duration, lang=lang)
    with Live(initial, console=console, refresh_per_second=4, transient=True) as live:
        def _on_sample(_sample, samples_so_far):
            live.update(
                build_watch_live_panel(
                    info.name, info.total_mb, samples_so_far, duration=duration, lang=lang
                )
            )

        return watch_gpu(
            device_index=device,
            duration=duration,
            interval=interval,
            pid=pid,
            on_sample=_on_sample,
        )


@click.group(invoke_without_command=True)
@click.option(
    "--lang",
    default="auto",
    show_default=True,
    type=click.Choice(["auto", "zh", "en"], case_sensitive=False),
    help="UI language (auto detects OS locale).",
)
@click.pass_context
def main(ctx: click.Context, lang: str) -> None:
    """vramdoc — VRAM Doctor for 8GB-16GB PyTorch users & shared GPU servers."""
    _configure_stdio()
    ctx.ensure_object(dict)
    ctx.obj["lang"] = lang.lower()
    if ctx.invoked_subcommand is None:
        resolved = _resolve_lang(ctx, lang)
        report = scan_gpu(device_index=0)
        render_scan(report, make_console(), lang=resolved)


@main.command()
def version() -> None:
    """Print vramdoc version."""
    click.echo(f"vramdoc {__version__}")


@main.command()
@click.option("--device", default=0, show_default=True, type=int, help="CUDA GPU index.")
@click.option("--all", "scan_all", is_flag=True, help="Scan all visible GPUs (multi-GPU servers).")
@click.option("--cmd", "show_cmd", is_flag=True, help="Show process user and command line.")
@click.option("--raw", is_flag=True, help="Show ungrouped per-PID rows.")
@click.option("--top", default=8, show_default=True, type=int, help="Max rows to display.")
@click.option("--verbose", is_flag=True, help="Show more process rows.")
@click.option(
    "--lang",
    default="auto",
    type=click.Choice(["auto", "zh", "en"], case_sensitive=False),
    help="UI language.",
)
@click.option("--json", "as_json", is_flag=True, help="Emit raw JSON report.")
@click.pass_context
def scan(
    ctx: click.Context,
    device: int,
    scan_all: bool,
    show_cmd: bool,
    raw: bool,
    top: int,
    verbose: bool,
    lang: str,
    as_json: bool,
) -> None:
    """Inspect real per-process VRAM usage, zombie holders, and VRAM assassins."""
    resolved_lang = _resolve_lang(ctx, lang)
    if scan_all:
        reports = scan_all_gpus()
        if as_json:
            click.echo(json.dumps([r.to_dict() for r in reports], indent=2, ensure_ascii=False))
            return
        render_scan_all(
            reports,
            make_console(),
            top=top,
            show_cmd=show_cmd,
            grouped=not raw,
            lang=resolved_lang,
            verbose=verbose,
        )
        return

    report = scan_gpu(device_index=device)
    if as_json:
        click.echo(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        return
    render_scan(
        report,
        make_console(),
        top=top,
        show_cmd=show_cmd,
        grouped=not raw,
        lang=resolved_lang,
        verbose=verbose,
    )


@main.command()
@click.option("--device", default=0, show_default=True, type=int, help="CUDA GPU index.")
@click.option(
    "--duration",
    default=5.0,
    show_default=True,
    type=float,
    help="Watch window in seconds (0 = continuous until Ctrl+C).",
)
@click.option("--interval", default=0.5, show_default=True, type=float, help="Sampling interval in seconds.")
@click.option("--pid", default=None, type=int, help="Optional target process PID to monitor.")
@click.option(
    "--lang",
    default="auto",
    type=click.Choice(["auto", "zh", "en"], case_sensitive=False),
    help="UI language.",
)
@click.option("--json", "as_json", is_flag=True, help="Emit raw JSON report.")
@click.pass_context
def watch(
    ctx: click.Context,
    device: int,
    duration: float,
    interval: float,
    pid: Optional[int],
    lang: str,
    as_json: bool,
) -> None:
    """Live GPU/CPU monitor to catch throttling, starvation, leaks, or noisy neighbors."""
    resolved_lang = _resolve_lang(ctx, lang)
    report = _run_watch_with_live(
        device=device,
        duration=duration,
        interval=interval,
        pid=pid,
        lang=resolved_lang,
        as_json=as_json,
    )
    if as_json:
        click.echo(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        return
    render_watch(report, make_console(), lang=resolved_lang)


@main.command()
@click.option("--device", default=0, show_default=True, type=int, help="CUDA GPU index.")
@click.option(
    "--lang",
    default="auto",
    type=click.Choice(["auto", "zh", "en"], case_sensitive=False),
    help="UI language.",
)
@click.option("--json", "as_json", is_flag=True, help="Emit raw JSON report.")
@click.pass_context
def doctor(ctx: click.Context, device: int, lang: str, as_json: bool) -> None:
    """All-in-one checkup: instant VRAM attribution scan + 3s live telemetry check."""
    resolved_lang = _resolve_lang(ctx, lang)
    scan_rep = scan_gpu(device_index=device)
    watch_rep = _run_watch_with_live(
        device=device,
        duration=3.0,
        interval=0.5,
        pid=None,
        lang=resolved_lang,
        as_json=as_json,
    )
    if as_json:
        click.echo(
            json.dumps(
                {"scan": scan_rep.to_dict(), "watch": watch_rep.to_dict()},
                indent=2,
                ensure_ascii=False,
            )
        )
        return
    console = make_console()
    render_scan(scan_rep, console, top=8, grouped=True, lang=resolved_lang)
    render_watch(watch_rep, console, lang=resolved_lang)


@main.command()
@click.option("--device", default=0, show_default=True, type=int, help="CUDA GPU index.")
@click.option("--quick", is_flag=True, help="Run smaller fast micro-benchmarks.")
@click.option("--no-cache", is_flag=True, help="Do not write ~/.vramdoc/hardware_profile.json.")
@click.option(
    "--lang",
    default="auto",
    type=click.Choice(["auto", "zh", "en"], case_sensitive=False),
    help="UI language.",
)
@click.option("--json", "as_json", is_flag=True, help="Emit raw JSON report.")
@click.pass_context
def bench(
    ctx: click.Context,
    device: int,
    quick: bool,
    no_cache: bool,
    lang: str,
    as_json: bool,
) -> None:
    """Measure real GEMM TFLOPS, VRAM bandwidth, PCIe H2D speed, and Roofline Ridge Points."""
    resolved_lang = _resolve_lang(ctx, lang)
    console = make_console()
    from vramdoc.benchmark import run_benchmark

    if (not as_json) and console.is_terminal:
        with console.status(t("bench_spinner", resolved_lang), spinner="dots"):
            result = run_benchmark(device_index=device, quick=quick, save_cache=not no_cache)
    else:
        result = run_benchmark(device_index=device, quick=quick, save_cache=not no_cache)

    if as_json:
        click.echo(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
        return
    render_benchmark(result, console, lang=resolved_lang)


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
@click.option("--verbose", is_flag=True, help="Show all hotspots and all prescription tips.")
@click.option(
    "--lang",
    default="auto",
    type=click.Choice(["auto", "zh", "en"], case_sensitive=False),
    help="UI language.",
)
@click.option("--json", "as_json", is_flag=True, help="Emit raw JSON report.")
@click.pass_context
def fit(
    ctx: click.Context,
    preset: Optional[str],
    target: Optional[str],
    device: int,
    target_batch: int,
    max_batch: int,
    headroom: float,
    with_bench: bool,
    verbose: bool,
    lang: str,
    as_json: bool,
) -> None:
    """Profile PyTorch VRAM anatomy, find safe batch sizes, and suggest fixes."""
    if bool(preset) == bool(target):
        raise click.UsageError("Provide exactly one of --preset or --target.")

    resolved_lang = _resolve_lang(ctx, lang)
    console = make_console()
    from vramdoc.presets import get_preset, load_custom_target
    from vramdoc.profiler import diagnose

    spec = get_preset(preset) if preset else load_custom_target(target or "")
    if (not as_json) and console.is_terminal:
        with console.status(t("fit_spinner", resolved_lang, msg=spec.name), spinner="dots") as status:
            report = diagnose(
                spec,
                device_index=device,
                target_effective_batch=target_batch,
                max_batch_size=max_batch,
                headroom_mb=headroom,
                with_bench=with_bench,
                on_progress=lambda msg: status.update(t("fit_spinner", resolved_lang, msg=msg)),
            )
    else:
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
    render_diagnosis(report, console, lang=resolved_lang, verbose=verbose)


if __name__ == "__main__":
    main()
