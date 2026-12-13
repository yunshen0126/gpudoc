"""Command-line interface for gpudoc v0.2."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import NoReturn, Optional

import click

from gpudoc import __version__
from gpudoc.i18n import detect_lang, t

_PRESET_NAMES = ["resnet50", "vit_b_16", "gpt2_small", "mlp_heavy"]


def _fail(msg: str) -> NoReturn:
    """Exit cleanly with a single-line human-readable error (never a raw Python traceback)."""
    raise click.ClickException(msg)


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


class GroupedGroup(click.Group):
    """Click group displaying subcommands in tidy, task-oriented categories."""

    _GROUPS = [
        ("Monitor & Inspect", ["scan", "ui", "watch", "doctor", "serve"]),
        ("Run, Debug & Auto-Fix", ["run", "fix", "trace", "shield", "clean"]),
        ("Models & Tuning", ["can", "launch", "fit", "bench"]),
        ("AI Agents", ["mcp"]),
    ]

    def format_commands(self, ctx: click.Context, formatter: click.HelpFormatter) -> None:
        cmds = {}
        for sub in self.list_commands(ctx):
            cmd = self.get_command(ctx, sub)
            if cmd is None or cmd.hidden:
                continue
            cmds[sub] = cmd

        if not cmds:
            return

        limit = formatter.width - 6 - max((len(n) for n in cmds), default=0)
        seen = set()
        for title, names in self._GROUPS:
            rows = []
            for name in names:
                cmd = cmds.get(name)
                if cmd is not None:
                    seen.add(name)
                    rows.append((name, cmd.get_short_help_str(limit=limit)))
            if rows:
                with formatter.section(title):
                    formatter.write_dl(rows)

        extra = [(n, c.get_short_help_str(limit=limit)) for n, c in cmds.items() if n not in seen]
        if extra:
            with formatter.section("Other"):
                formatter.write_dl(extra)


def _run_watch_with_live(
    device: int,
    duration: float,
    interval: float,
    pid: Optional[int],
    lang: str,
    as_json: bool,
):
    from rich.live import Live

    from gpudoc.render import build_watch_live_panel, make_console
    from gpudoc.scanner import get_gpu_info
    from gpudoc.watcher import watch_gpu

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


@click.group(cls=GroupedGroup, invoke_without_command=True)
@click.version_option(__version__, "--version", "-V", prog_name="gpudoc")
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
    """gpudoc — VRAM Doctor for 8GB-16GB PyTorch users & shared GPU servers."""
    _configure_stdio()
    ctx.ensure_object(dict)
    ctx.obj["lang"] = lang.lower()
    if ctx.invoked_subcommand is None:
        from gpudoc.render import make_console, render_scan
        from gpudoc.scanner import scan_gpu

        resolved = _resolve_lang(ctx, lang)
        console = make_console()
        if console.is_terminal and not oneshot:
            from gpudoc.shell import run_interactive_shell

            run_interactive_shell(device_index=0, lang=resolved)
        else:
            report = scan_gpu(device_index=0)
            render_scan(report, console, lang=resolved)


@main.command(hidden=True)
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
    from gpudoc.shell import run_interactive_shell

    run_interactive_shell(device_index=device, lang=_resolve_lang(ctx, lang))


@main.command(hidden=True)
def version() -> None:
    """Print gpudoc version."""
    click.echo(f"gpudoc {__version__}")


@main.command()
@click.option("--device", default=0, show_default=True, type=click.IntRange(min=0), help="CUDA GPU index.")
@click.option("--all", "scan_all", is_flag=True, help="Scan all visible GPUs (multi-GPU servers).")
@click.option("--cmd", "show_cmd", is_flag=True, help="Show process user and command line.")
@click.option("--raw", is_flag=True, help="Show ungrouped per-PID rows.")
@click.option("--top", default=8, show_default=True, type=click.IntRange(min=1), help="Max rows to display.")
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
    from gpudoc.render import make_console, render_scan, render_scan_all
    from gpudoc.scanner import scan_all_gpus, scan_gpu

    resolved_lang = _resolve_lang(ctx, lang)
    try:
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
    except (ValueError, RuntimeError) as exc:
        _fail(str(exc))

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
@click.option("--device", default=0, show_default=True, type=click.IntRange(min=0), help="CUDA GPU index.")
@click.option(
    "--duration",
    default=5.0,
    show_default=True,
    type=click.FloatRange(min=0.0),
    help="Watch window in seconds (0 = continuous until Ctrl+C).",
)
@click.option("--interval", default=0.5, show_default=True, type=click.FloatRange(min=0.1), help="Sampling interval in seconds.")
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
    from gpudoc.render import make_console, render_watch

    resolved_lang = _resolve_lang(ctx, lang)
    try:
        report = _run_watch_with_live(
            device=device,
            duration=duration,
            interval=interval,
            pid=pid,
            lang=resolved_lang,
            as_json=as_json,
        )
    except (ValueError, RuntimeError) as exc:
        _fail(str(exc))
    if as_json:
        click.echo(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        return
    render_watch(report, make_console(), lang=resolved_lang)


@main.command()
@click.option("--device", default=0, show_default=True, type=click.IntRange(min=0), help="CUDA GPU index.")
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
    from gpudoc.render import make_console, render_scan, render_watch
    from gpudoc.scanner import scan_gpu

    resolved_lang = _resolve_lang(ctx, lang)
    try:
        scan_rep = scan_gpu(device_index=device)
        watch_rep = _run_watch_with_live(
            device=device,
            duration=3.0,
            interval=0.5,
            pid=None,
            lang=resolved_lang,
            as_json=as_json,
        )
    except (ValueError, RuntimeError) as exc:
        _fail(str(exc))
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
@click.option("--device", default=0, show_default=True, type=click.IntRange(min=0), help="CUDA GPU index.")
@click.option("--quick", is_flag=True, help="Run smaller fast micro-benchmarks.")
@click.option("--no-cache", is_flag=True, help="Do not write ~/.gpudoc/hardware_profile.json.")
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
    from gpudoc.benchmark import run_benchmark
    from gpudoc.render import make_console, render_benchmark

    resolved_lang = _resolve_lang(ctx, lang)
    console = make_console()
    try:
        if (not as_json) and console.is_terminal:
            with console.status(t("bench_spinner", resolved_lang), spinner="dots"):
                result = run_benchmark(device_index=device, quick=quick, save_cache=not no_cache)
        else:
            result = run_benchmark(device_index=device, quick=quick, save_cache=not no_cache)
    except (ValueError, RuntimeError) as exc:
        _fail(str(exc))

    if export_path:
        from gpudoc.exporter import export_bench_svg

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
@click.option("--device", default=0, show_default=True, type=click.IntRange(min=0), help="CUDA GPU index.")
@click.option("--target-batch", default=32, show_default=True, type=click.IntRange(min=1), help="Desired effective batch size.")
@click.option("--max-batch", default=128, show_default=True, type=click.IntRange(min=1), help="Upper bound for batch search.")
@click.option("--headroom", default=512.0, show_default=True, type=click.FloatRange(min=0.0), help="Safety VRAM margin in MiB.")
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

    from gpudoc.presets import get_preset, load_custom_target
    from gpudoc.profiler import diagnose
    from gpudoc.render import make_console, render_diagnosis

    resolved_lang = _resolve_lang(ctx, lang)
    console = make_console()
    try:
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
    except (ValueError, FileNotFoundError, RuntimeError, AttributeError, ImportError, OSError) as exc:
        _fail(str(exc))

    if export_path:
        from gpudoc.exporter import export_fit_svg

        saved = export_fit_svg(report, export_path)
        if not as_json:
            console.print(f"[green]{t('export_saved', resolved_lang, path=saved)}[/]")

    if as_json:
        click.echo(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        return
    render_diagnosis(report, console, lang=resolved_lang, verbose=verbose)


@main.command("can-i-run", hidden=True)
@click.argument("model")
@click.option("--seq", default=2048, show_default=True, type=click.IntRange(min=1), help="Target sequence length.")
@click.option("--batch", default=1, show_default=True, type=click.IntRange(min=1), help="Target batch size.")
@click.option("--vram-gb", default=None, type=click.FloatRange(min=0.5), help="Optional override GPU VRAM in GB.")
@click.option("--device", default=0, show_default=True, type=click.IntRange(min=0), help="CUDA GPU index.")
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
    from gpudoc.estimator import estimate_can_i_run
    from gpudoc.render import make_console, render_can_i_run

    resolved_lang = _resolve_lang(ctx, lang)
    console = make_console()
    try:
        report = estimate_can_i_run(
            model_query=model,
            vram_gb=vram_gb,
            seq_len=seq,
            batch_size=batch,
            device_index=device,
            allow_network=not offline,
        )
    except (ValueError, RuntimeError) as exc:
        _fail(str(exc))

    if export_path:
        from gpudoc.exporter import export_can_i_run_svg

        saved = export_can_i_run_svg(report, export_path)
        if not as_json:
            console.print(f"[green]{t('export_saved', resolved_lang, path=saved)}[/]")

    if as_json:
        click.echo(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        return
    render_can_i_run(report, console, lang=resolved_lang)


@main.command("can")
@click.argument("model")
@click.option("--seq", default=2048, show_default=True, type=click.IntRange(min=1), help="Target sequence length.")
@click.option("--batch", default=1, show_default=True, type=click.IntRange(min=1), help="Target batch size.")
@click.option("--vram-gb", default=None, type=click.FloatRange(min=0.5), help="Optional override GPU VRAM in GB.")
@click.option("--device", default=0, show_default=True, type=click.IntRange(min=0), help="CUDA GPU index.")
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
    """Zero-download VRAM estimator for LLMs/Diffusion/Audio models."""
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
@click.option("--device", default=0, show_default=True, type=click.IntRange(min=0), help="CUDA GPU index.")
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
    from gpudoc.booster import clean_vram
    from gpudoc.render import make_console, render_clean

    resolved_lang = _resolve_lang(ctx, lang)
    try:
        rep = clean_vram(
            device_index=device,
            dry_run=dry_run,
            include_ollama=not no_ollama,
            include_wallpaper=not no_wallpaper,
            include_zombies=zombies,
            yes=yes,
        )
    except (ValueError, RuntimeError) as exc:
        _fail(str(exc))
    if as_json:
        click.echo(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False))
        return
    render_clean(rep, make_console(), lang=resolved_lang)


@main.command(context_settings={"ignore_unknown_options": True})
@click.option("--device", default=0, show_default=True, type=click.IntRange(min=0), help="CUDA GPU index.")
@click.option("--boost", "use_boost", is_flag=True, help="Clear background VRAM before running and restore on exit.")
@click.option("--trace", "use_trace", is_flag=True, help="Record interactive offline HTML VRAM timeline report.")
@click.option("--trace-out", default="gpudoc_trace.html", show_default=True, help="Output HTML path when --trace is enabled.")
@click.option("--shield", "use_shield", is_flag=True, help="Enable anti-OOM airbag (expandable segments, emergency clean, alerts).")
@click.option("--panic-mb", default=512.0, show_default=True, type=click.FloatRange(min=0.0), help="Trigger emergency cleanup below this free VRAM MiB (with --shield).")
@click.option("--webhook", default=None, help="Webhook URL for completion/crash alerts (with --shield).")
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
    use_trace: bool,
    trace_out: str,
    use_shield: bool,
    panic_mb: float,
    webhook: Optional[str],
    lang: str,
    as_json: bool,
    command: tuple[str, ...],
) -> None:
    """Run command with OOM Coroner (composable: --boost, --trace, --shield)."""
    from gpudoc.render import make_console, render_run_report, render_shield_report, render_trace_report

    resolved_lang = _resolve_lang(ctx, lang)
    console = make_console()

    if use_trace:
        from gpudoc.tracer import run_trace

        try:
            tr_rep = run_trace(
                list(command),
                out_html=trace_out,
                device_index=device,
                lang=resolved_lang,
                boost=use_boost,
            )
        except (ValueError, RuntimeError) as exc:
            _fail(str(exc))
        if as_json:
            click.echo(json.dumps(tr_rep.to_dict(), indent=2, ensure_ascii=False))
        else:
            render_trace_report(tr_rep, console, lang=resolved_lang)
        ctx.exit(tr_rep.exit_code)
        return

    if use_shield:
        from gpudoc.shield import run_shielded

        try:
            sh_rep = run_shielded(
                list(command),
                panic_mb=panic_mb,
                webhook_url=webhook,
                device_index=device,
                lang=resolved_lang,
            )
        except (ValueError, RuntimeError) as exc:
            _fail(str(exc))
        if as_json:
            click.echo(json.dumps(sh_rep.to_dict(), indent=2, ensure_ascii=False))
        else:
            render_shield_report(sh_rep, console, lang=resolved_lang)
        ctx.exit(sh_rep.exit_code)
        return

    if use_boost and not as_json:
        console.print(f"[cyan]{t('boost_enter', resolved_lang)}[/]")

    from gpudoc.runner import run_monitored

    try:
        rep = run_monitored(list(command), device_index=device, boost=use_boost)
    except (ValueError, RuntimeError) as exc:
        _fail(str(exc))
    if use_boost and rep.boost_report and rep.boost_report.wallpaper_exe_paused and not as_json:
        console.print(f"[green]{t('boost_exit', resolved_lang)}[/]")

    if as_json:
        click.echo(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False))
    else:
        render_run_report(rep, console, lang=resolved_lang)
    ctx.exit(rep.exit_code)


@main.command(hidden=True, context_settings={"ignore_unknown_options": True})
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
    from gpudoc.mcp_server import get_mcp_client_config, serve_stdio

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
    from gpudoc.tui import run_tui

    run_tui(device_index=device, lang=resolved_lang, once=once)


@main.command()
@click.argument("target_path", type=click.Path(exists=True))
@click.option("--apply", "apply_patch", is_flag=True, help="Apply fix in-place (saves .bak backup).")
@click.option("--output", "-o", default=None, type=click.Path(dir_okay=False), help="Write patched script to another path (single-file mode).")
@click.option("--verify", is_flag=True, help="Run Before vs After live verification on GPU (single-file mode).")
@click.option("--device", default=0, show_default=True, type=click.IntRange(min=0), help="CUDA GPU index for verification.")
@click.option("--lang", default="auto", type=click.Choice(["auto", "zh", "en"], case_sensitive=False), help="UI language.")
@click.option("--json", "as_json", is_flag=True, help="Emit raw JSON report.")
@click.pass_context
def fix(
    ctx: click.Context,
    target_path: str,
    apply_patch: bool,
    output: Optional[str],
    verify: bool,
    device: int,
    lang: str,
    as_json: bool,
) -> None:
    """Auto-diagnose & patch PyTorch OOM/perf anti-patterns in a file or project directory."""
    from dataclasses import asdict

    from gpudoc.fixer import fix_directory, fix_script
    from gpudoc.render import make_console, render_fix_directory_report, render_fix_report

    resolved_lang = _resolve_lang(ctx, lang)
    p = Path(target_path)
    if p.is_dir():
        if verify or output:
            _fail("--verify and --output only support a single .py file, not a directory.")
        try:
            d_rep = fix_directory(str(p), apply=apply_patch, lang=resolved_lang)
        except (ValueError, OSError) as exc:
            _fail(str(exc))
        if as_json:
            click.echo(json.dumps(asdict(d_rep), indent=2, ensure_ascii=False))
        else:
            render_fix_directory_report(d_rep, make_console(), lang=resolved_lang)
        return

    try:
        rep = fix_script(
            script_path=target_path,
            apply=apply_patch,
            output_path=output,
            verify=verify,
            device_index=device,
            lang=resolved_lang,
        )
    except (SyntaxError, UnicodeDecodeError, FileNotFoundError, ValueError) as exc:
        _fail(f"Unable to analyze {target_path}: {exc}")

    if as_json:
        payload = asdict(rep)
        click.echo(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        render_fix_report(rep, make_console(), lang=resolved_lang)


@main.command(context_settings={"ignore_unknown_options": True})
@click.option("--out", default="gpudoc_trace.html", show_default=True, help="Output self-contained HTML trace path.")
@click.option("--device", default=0, show_default=True, type=click.IntRange(min=0), help="CUDA GPU index.")
@click.option("--interval", default=0.25, show_default=True, type=click.FloatRange(min=0.05), help="Telemetry sampling interval (seconds).")
@click.option("--boost", "use_boost", is_flag=True, help="Clear background VRAM before tracing.")
@click.option("--lang", default="auto", type=click.Choice(["auto", "zh", "en"], case_sensitive=False), help="UI language.")
@click.option("--json", "as_json", is_flag=True, help="Emit raw JSON report.")
@click.argument("command", nargs=-1, required=True)
@click.pass_context
def trace(
    ctx: click.Context,
    out: str,
    device: int,
    interval: float,
    use_boost: bool,
    lang: str,
    as_json: bool,
    command: tuple[str, ...],
) -> None:
    """Record VRAM/GPU timeline + source allocation hotspots into an offline interactive HTML report."""
    from gpudoc.render import make_console, render_trace_report
    from gpudoc.tracer import run_trace

    resolved_lang = _resolve_lang(ctx, lang)
    try:
        rep = run_trace(
            list(command),
            out_html=out,
            device_index=device,
            interval_s=interval,
            lang=resolved_lang,
            boost=use_boost,
        )
    except (ValueError, RuntimeError) as exc:
        _fail(str(exc))
    if as_json:
        click.echo(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False))
    else:
        render_trace_report(rep, make_console(), lang=resolved_lang)
    ctx.exit(rep.exit_code)


@main.command(context_settings={"ignore_unknown_options": True})
@click.option("--panic-mb", default=512.0, show_default=True, type=click.FloatRange(min=0.0), help="Trigger emergency cleanup below this free VRAM MiB.")
@click.option("--warn-temp", default=84.0, show_default=True, type=click.FloatRange(min=30.0), help="Emit thermal warning above this GPU temp (C).")
@click.option("--webhook", default=None, help="Feishu/DingTalk/WeCom/Discord/Slack webhook URL for alerts.")
@click.option("--dump-dir", default=None, help="Directory for crash dump JSON files.")
@click.option("--device", default=0, show_default=True, type=click.IntRange(min=0), help="CUDA GPU index.")
@click.option("--interval", default=1.0, show_default=True, type=click.FloatRange(min=0.2), help="Shield polling interval (seconds).")
@click.option("--lang", default="auto", type=click.Choice(["auto", "zh", "en"], case_sensitive=False), help="UI language.")
@click.option("--json", "as_json", is_flag=True, help="Emit raw JSON report.")
@click.argument("command", nargs=-1, required=True)
@click.pass_context
def shield(
    ctx: click.Context,
    panic_mb: float,
    warn_temp: float,
    webhook: Optional[str],
    dump_dir: Optional[str],
    device: int,
    interval: float,
    lang: str,
    as_json: bool,
    command: tuple[str, ...],
) -> None:
    """Overnight training anti-OOM airbag with auto-reclaim, crash dump, and webhook notifications."""
    from gpudoc.render import make_console, render_shield_report
    from gpudoc.shield import run_shielded

    resolved_lang = _resolve_lang(ctx, lang)
    try:
        rep = run_shielded(
            list(command),
            panic_mb=panic_mb,
            warn_temp_c=warn_temp,
            webhook_url=webhook,
            dump_dir=dump_dir,
            device_index=device,
            poll_interval_s=interval,
            lang=resolved_lang,
        )
    except (ValueError, RuntimeError) as exc:
        _fail(str(exc))
    if as_json:
        click.echo(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False))
    else:
        render_shield_report(rep, make_console(), lang=resolved_lang)
    ctx.exit(rep.exit_code)


@main.command()
@click.argument("model")
@click.option(
    "--engine",
    default="auto",
    show_default=True,
    type=click.Choice(["auto", "ollama", "llama-server", "vllm"], case_sensitive=False),
    help="Target inference engine.",
)
@click.option("--vram-gb", default=None, type=click.FloatRange(min=0.5), help="Simulate specific GPU VRAM budget in GB.")
@click.option("--device", default=0, show_default=True, type=click.IntRange(min=0), help="CUDA GPU index.")
@click.option("--ctx", "ctx_override", default=None, type=click.IntRange(min=128), help="Override target context length.")
@click.option("--boost", "use_boost", is_flag=True, help="Reclaim background VRAM before computing/launching.")
@click.option("--exec", "do_exec", is_flag=True, help="Execute the recommended launch command immediately.")
@click.option("--offline", is_flag=True, help="Use built-in model presets only (skip HuggingFace lookup).")
@click.option("--lang", default="auto", type=click.Choice(["auto", "zh", "en"], case_sensitive=False), help="UI language.")
@click.option("--json", "as_json", is_flag=True, help="Emit raw JSON report.")
@click.pass_context
def launch(
    ctx: click.Context,
    model: str,
    engine: str,
    vram_gb: Optional[float],
    device: int,
    ctx_override: Optional[int],
    use_boost: bool,
    do_exec: bool,
    offline: bool,
    lang: str,
    as_json: bool,
) -> None:
    """Compute optimal quant/ctx/layer-offload flags for Ollama, llama-server, or vLLM (and optionally --exec)."""
    from gpudoc.launcher import build_launch_plan, execute_launch_plan
    from gpudoc.render import make_console, render_launch_plan

    resolved_lang = _resolve_lang(ctx, lang)
    console = make_console()
    try:
        rep = build_launch_plan(
            model_query=model,
            engine=engine,
            vram_gb=vram_gb,
            device_index=device,
            boost=use_boost,
            allow_network=not offline,
            ctx_override=ctx_override,
            lang=resolved_lang,
        )
    except (ValueError, RuntimeError) as exc:
        _fail(str(exc))

    if do_exec and rep.primary_plan is not None:
        if not as_json:
            render_launch_plan(rep, console, lang=resolved_lang)
            console.print(f"[cyan]{t('launch_executing', resolved_lang, cmd=rep.primary_plan.command_str)}[/]")
        try:
            code = execute_launch_plan(rep)
        except (OSError, FileNotFoundError) as exc:
            _fail(f"Failed to launch `{rep.primary_plan.command[0]}`: {exc}")
        if as_json:
            click.echo(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False))
        ctx.exit(code)
    elif as_json:
        click.echo(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False))
    else:
        render_launch_plan(rep, console, lang=resolved_lang)


@main.command()
@click.option("--host", default="127.0.0.1", show_default=True, help="Bind host address.")
@click.option("--port", default=8765, show_default=True, type=click.IntRange(min=1, max=65535), help="Bind TCP port.")
@click.option("--token", default=None, help="Optional bearer/query token for /api/* routes.")
@click.option("--lang", default="auto", type=click.Choice(["auto", "zh", "en"], case_sensitive=False), help="UI language.")
@click.pass_context
def serve(ctx: click.Context, host: str, port: int, token: Optional[str], lang: str) -> None:
    """Start zero-dependency live multi-GPU Web Cockpit & JSON telemetry server."""
    from gpudoc.render import make_console
    from gpudoc.server import serve_dashboard

    resolved_lang = _resolve_lang(ctx, lang)
    console = make_console()
    console.print(f"[bold cyan]{t('serve_banner', resolved_lang, host=host, port=port)}[/]")
    try:
        serve_dashboard(host=host, port=port, token=token, lang=resolved_lang)
    except OSError as exc:
        _fail(f"Unable to bind {host}:{port}: {exc}")


if __name__ == "__main__":
    main()
