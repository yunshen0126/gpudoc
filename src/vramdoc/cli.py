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
    render_can_i_run,
    render_clean,
    render_diagnosis,
    render_run_report,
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
@click.option("--oneshot", is_flag=True, help="Run instant scan once and exit instead of interactive console.")
@click.pass_context
def main(ctx: click.Context, lang: str, oneshot: bool) -> None:
    """vramdoc — VRAM Doctor for 8GB-16GB PyTorch users & shared GPU servers."""
    _configure_stdio()
    ctx.ensure_object(dict)
    ctx.obj["lang"] = lang.lower()
    if ctx.invoked_subcommand is None:
        resolved = _resolve_lang(ctx, lang)
        console = make_console()
        if console.is_terminal and not oneshot:
            from vramdoc.shell import run_interactive_shell

            run_interactive_shell(device_index=0, lang=resolved)
        else:
            report = scan_gpu(device_index=0)
            render_scan(report, console, lang=resolved)


@main.command()
@click.option("--device", default=0, show_default=True, type=int, help="CUDA GPU index.")
@click.option(
    "--lang",
    default="auto",
    type=click.Choice(["auto", "zh", "en"], case_sensitive=False),
    help="UI language.",
)
@click.pass_context
def shell(ctx: click.Context, device: int, lang: str) -> None:
    """Launch Agent-style interactive slash/natural-language console."""
    from vramdoc.shell import run_interactive_shell

    run_interactive_shell(device_index=device, lang=_resolve_lang(ctx, lang))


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
@click.option("--export", "export_path", default=None, help="Export dark SVG card to PATH.")
@click.option("--json", "as_json", is_flag=True, help="Emit raw JSON report.")
@click.pass_context
def bench(
    ctx: click.Context,
    device: int,
    quick: bool,
    no_cache: bool,
    lang: str,
    export_path: Optional[str],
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

    if export_path:
        from vramdoc.exporter import export_bench_svg

        saved = export_bench_svg(result, export_path)
        if not as_json:
            console.print(f"[green]{t('export_saved', resolved_lang, path=saved)}[/]")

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
@click.option("--export", "export_path", default=None, help="Export dark SVG card to PATH.")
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
    export_path: Optional[str],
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
        def _fit_prog(ev: str, kw: dict) -> None:
            key = f"fit_prog_{ev}" if ev in ("scan", "probe", "hotspots", "bench") else "fit_spinner"
            status.update(t(key, resolved_lang, msg=ev, **kw))

        with console.status(t("fit_spinner", resolved_lang, msg=spec.name), spinner="dots") as status:
            report = diagnose(
                spec,
                device_index=device,
                target_effective_batch=target_batch,
                max_batch_size=max_batch,
                headroom_mb=headroom,
                with_bench=with_bench,
                on_progress=_fit_prog,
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

    if export_path:
        from vramdoc.exporter import export_fit_svg

        saved = export_fit_svg(report, export_path)
        if not as_json:
            console.print(f"[green]{t('export_saved', resolved_lang, path=saved)}[/]")

    if as_json:
        click.echo(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        return
    render_diagnosis(report, console, lang=resolved_lang, verbose=verbose)


@main.command("can-i-run")
@click.argument("model")
@click.option("--seq", default=2048, show_default=True, type=int, help="Target sequence length.")
@click.option("--batch", default=1, show_default=True, type=int, help="Target batch size.")
@click.option("--vram-gb", default=None, type=float, help="Optional override GPU VRAM in GB.")
@click.option("--device", default=0, show_default=True, type=int, help="CUDA GPU index.")
@click.option("--offline", is_flag=True, help="Do not query HuggingFace for config.json.")
@click.option("--export", "export_path", default=None, help="Export dark SVG card to PATH.")
@click.option(
    "--lang",
    default="auto",
    type=click.Choice(["auto", "zh", "en"], case_sensitive=False),
    help="UI language.",
)
@click.option("--json", "as_json", is_flag=True, help="Emit raw JSON report.")
@click.pass_context
def can_i_run(
    ctx: click.Context,
    model: str,
    seq: int,
    batch: int,
    vram_gb: Optional[float],
    device: int,
    offline: bool,
    export_path: Optional[str],
    lang: str,
    as_json: bool,
) -> None:
    """Zero-download VRAM estimator for LLMs/Diffusion/Audio models."""
    resolved_lang = _resolve_lang(ctx, lang)
    console = make_console()
    from vramdoc.estimator import estimate_can_i_run

    report = estimate_can_i_run(
        model_query=model,
        vram_gb=vram_gb,
        seq_len=seq,
        batch_size=batch,
        device_index=device,
        allow_network=not offline,
    )
    if export_path:
        from vramdoc.exporter import export_can_i_run_svg

        saved = export_can_i_run_svg(report, export_path)
        if not as_json:
            console.print(f"[green]{t('export_saved', resolved_lang, path=saved)}[/]")

    if as_json:
        click.echo(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        return
    render_can_i_run(report, console, lang=resolved_lang)


@main.command("can")
@click.argument("model")
@click.option("--seq", default=2048, show_default=True, type=int, help="Target sequence length.")
@click.option("--batch", default=1, show_default=True, type=int, help="Target batch size.")
@click.option("--vram-gb", default=None, type=float, help="Optional override GPU VRAM in GB.")
@click.option("--device", default=0, show_default=True, type=int, help="CUDA GPU index.")
@click.option("--offline", is_flag=True, help="Do not query HuggingFace for config.json.")
@click.option("--export", "export_path", default=None, help="Export dark SVG card to PATH.")
@click.option(
    "--lang",
    default="auto",
    type=click.Choice(["auto", "zh", "en"], case_sensitive=False),
    help="UI language.",
)
@click.option("--json", "as_json", is_flag=True, help="Emit raw JSON report.")
@click.pass_context
def can_alias(
    ctx: click.Context,
    model: str,
    seq: int,
    batch: int,
    vram_gb: Optional[float],
    device: int,
    offline: bool,
    export_path: Optional[str],
    lang: str,
    as_json: bool,
) -> None:
    """Short alias for `vramdoc can-i-run`."""
    ctx.invoke(
        can_i_run,
        model=model,
        seq=seq,
        batch=batch,
        vram_gb=vram_gb,
        device=device,
        offline=offline,
        export_path=export_path,
        lang=lang,
        as_json=as_json,
    )


@main.command()
@click.option("--device", default=0, show_default=True, type=int, help="CUDA GPU index.")
@click.option("--dry-run", is_flag=True, help="Preview actions without altering processes.")
@click.option("--no-ollama", is_flag=True, help="Skip unloading Ollama models.")
@click.option("--no-wallpaper", is_flag=True, help="Skip pausing Wallpaper Engine.")
@click.option("--zombies", is_flag=True, help="Include suspected zombie compute processes.")
@click.option("--yes", is_flag=True, help="Confirm terminating suspected zombies.")
@click.option(
    "--lang",
    default="auto",
    type=click.Choice(["auto", "zh", "en"], case_sensitive=False),
    help="UI language.",
)
@click.option("--json", "as_json", is_flag=True, help="Emit raw JSON report.")
@click.pass_context
def clean(
    ctx: click.Context,
    device: int,
    dry_run: bool,
    no_ollama: bool,
    no_wallpaper: bool,
    zombies: bool,
    yes: bool,
    lang: str,
    as_json: bool,
) -> None:
    """Gracefully reclaim background VRAM (Ollama, Wallpaper Engine, zombies)."""
    resolved_lang = _resolve_lang(ctx, lang)
    from vramdoc.booster import clean_vram

    rep = clean_vram(
        device_index=device,
        dry_run=dry_run,
        include_ollama=not no_ollama,
        include_wallpaper=not no_wallpaper,
        include_zombies=zombies,
        yes=yes,
    )
    if as_json:
        click.echo(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False))
        return
    render_clean(rep, make_console(), lang=resolved_lang)


@main.command(context_settings={"ignore_unknown_options": True})
@click.option("--device", default=0, show_default=True, type=int, help="CUDA GPU index.")
@click.option("--boost", "use_boost", is_flag=True, help="Clear background VRAM before running and restore on exit.")
@click.option(
    "--lang",
    default="auto",
    type=click.Choice(["auto", "zh", "en"], case_sensitive=False),
    help="UI language.",
)
@click.option("--json", "as_json", is_flag=True, help="Emit raw JSON report.")
@click.argument("command", nargs=-1, required=True)
@click.pass_context
def run(
    ctx: click.Context,
    device: int,
    use_boost: bool,
    lang: str,
    as_json: bool,
    command: tuple[str, ...],
) -> None:
    """Wrap any command with zero-invasion PyTorch OOM Post-Mortem & GPU telemetry."""
    resolved_lang = _resolve_lang(ctx, lang)
    console = make_console()
    if use_boost and not as_json:
        console.print(f"[cyan]{t('boost_enter', resolved_lang)}[/]")

    from vramdoc.runner import run_monitored

    rep = run_monitored(list(command), device_index=device, boost=use_boost)
    if use_boost and rep.boost_report and rep.boost_report.wallpaper_exe_paused and not as_json:
        console.print(f"[green]{t('boost_exit', resolved_lang)}[/]")

    if as_json:
        click.echo(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False))
    else:
        render_run_report(rep, console, lang=resolved_lang)
    ctx.exit(rep.exit_code)


@main.command(context_settings={"ignore_unknown_options": True})
@click.option("--device", default=0, show_default=True, type=int, help="CUDA GPU index.")
@click.option(
    "--lang",
    default="auto",
    type=click.Choice(["auto", "zh", "en"], case_sensitive=False),
    help="UI language.",
)
@click.argument("command", nargs=-1, required=True)
@click.pass_context
def boost(
    ctx: click.Context,
    device: int,
    lang: str,
    command: tuple[str, ...],
) -> None:
    """Clear background VRAM, run your command with OOM coroner, and auto-restore on exit."""
    ctx.invoke(run, device=device, use_boost=True, lang=lang, as_json=False, command=command)


@main.command()
@click.option("--print-config", is_flag=True, help="Print Cursor/Claude/Antigravity MCP JSON config and exit.")
def mcp(print_config: bool) -> None:
    """Start stdio MCP server for AI Coding Agents."""
    from vramdoc.mcp_server import get_mcp_client_config, serve_stdio

    if print_config:
        click.echo(json.dumps(get_mcp_client_config(), indent=2, ensure_ascii=False))
        return
    serve_stdio()


@main.command()
@click.option("--device", default=0, show_default=True, type=int, help="CUDA GPU index.")
@click.option(
    "--lang",
    default="auto",
    type=click.Choice(["auto", "zh", "en"], case_sensitive=False),
    help="UI language.",
)
@click.option("--once", is_flag=True, help="Render one frame and exit (useful for snapshots/CI).")
@click.pass_context
def ui(ctx: click.Context, device: int, lang: str, once: bool) -> None:
    """Launch full-screen interactive GPU cockpit TUI."""
    resolved_lang = _resolve_lang(ctx, lang)
    from vramdoc.tui import run_tui

    run_tui(device_index=device, lang=resolved_lang, once=once)


if __name__ == "__main__":
    main()
