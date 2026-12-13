"""Claude Code / OpenCode style interactive console for gpudoc (`gpudoc` / `gpudoc shell`)."""

from __future__ import annotations

import re
import shlex
import sys

from rich.panel import Panel
from rich.text import Text

from gpudoc import __version__
from gpudoc.i18n import t
from gpudoc.render import (
    make_console,
    render_benchmark,
    render_can_i_run,
    render_clean,
    render_diagnosis,
    render_fix_report,
    render_launch_plan,
    render_run_report,
    render_scan,
    render_scan_all,
    render_shield_report,
    render_trace_report,
    render_watch,
)
from gpudoc.scanner import scan_all_gpus, scan_gpu

_MODEL_TOKEN_RE = re.compile(
    r"([a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+|"
    r"(?:qwen2\.5|llama3\.[12]|deepseek-r1|mistral|gemma2|gpt2|sdxl|flux\.1-dev|whisper)"
    r"[-:a-zA-Z0-9_.]*)",
    re.IGNORECASE,
)
_PY_PATH_RE = re.compile(r"([a-zA-Z0-9_./\\:-]+\.py)\b", re.IGNORECASE)


def parse_shell_input(raw: str) -> tuple[str, list[str]]:
    """Parse slash commands or natural-language Chinese/English queries into ``(intent, args)``."""
    text = (raw or "").strip()
    if not text:
        return ("noop", [])

    low = text.lower()
    if low in ("q", "quit", "exit", "/q", "/quit", "/exit", "退出"):
        return ("exit", [])
    if low in ("?", "/?", "/help", "help", "帮助"):
        return ("help", [])

    # Explicit slash commands
    if text.startswith("/"):
        try:
            parts = shlex.split(text[1:], posix=(sys.platform != "win32"))
        except ValueError:
            parts = text[1:].split()
        if not parts:
            return ("help", [])
        cmd = parts[0].lower()
        rest = parts[1:]
        alias_map = {
            "s": "scan",
            "scan": "scan",
            "ui": "ui",
            "w": "watch",
            "watch": "watch",
            "doc": "doctor",
            "doctor": "doctor",
            "can": "can",
            "can-i-run": "can",
            "fit": "fit",
            "run": "run",
            "boost": "boost",
            "fix": "fix",
            "trace": "trace",
            "shield": "shield",
            "launch": "launch",
            "serve": "serve",
            "clean": "clean",
            "bench": "bench",
            "mcp": "mcp",
            "lang": "lang",
            "help": "help",
            "q": "exit",
            "quit": "exit",
            "exit": "exit",
        }
        return (alias_map.get(cmd, "unknown"), rest if cmd in alias_map else [text])

    # Natural-language Chinese / English shortcuts (zero-latency local matching)
    if any(k in low for k in ("网页", "web", "浏览器", "serve")):
        return ("serve", [])
    py_match = _PY_PATH_RE.search(text)
    if py_match:
        py_path = py_match.group(1)
        if any(k in low for k in ("修一下", "修复", "自动修", "修bug", "修oom", "fix")):
            return ("fix", [py_path])
        if any(k in low for k in ("追踪", "时间线", "显微镜", "trace")):
            return ("trace", [py_path])
        if any(k in low for k in ("护航", "防爆", "通宵", "shield")):
            return ("shield", [py_path])

    if any(k in low for k in ("谁占", "显存占用", "看看显存", "查显存", "scan")):
        return ("scan", ["--all"] if ("多卡" in low or "all" in low) else [])
    if any(k in low for k in ("指挥舱", "面板", "tui", "仪表盘")):
        return ("ui", [])
    if any(k in low for k in ("全面体检", "体检", "doctor")):
        return ("doctor", [])
    if any(k in low for k in ("监控", "卡吗", "为什么慢", "降频", "watch")):
        return ("watch", [])
    if any(k in low for k in ("清场", "清理显存", "释放显存", "clean")):
        return ("clean", ["--dry-run"] if ("预演" in low or "dry" in low) else [])
    if any(k in low for k in ("跑分", "算力", "带宽", "bench")):
        return ("bench", ["--quick"])
    if "mcp" in low:
        return ("mcp", [])

    # Model launch vs feasibility queries
    if any(k in low for k in ("启动", "怎么启动", "怎么跑", "launch")):
        m = _MODEL_TOKEN_RE.search(text)
        if m:
            return ("launch", [m.group(1)])
    if any(k in low for k in ("能跑", "能不能", "跑得动", "够不够", "跑得了", "装得下", "can i run", "fit")):
        m = _MODEL_TOKEN_RE.search(text)
        if m:
            return ("can", [m.group(1)])

    # Direct .py path typed into prompt -> run with OOM coroner
    if py_match:
        try:
            parts = shlex.split(text, posix=(sys.platform != "win32"))
        except ValueError:
            parts = text.split()
        first = parts[0].lower() if parts else ""
        if first.endswith(".py") or first in ("python", "python3", "python.exe", "python3.exe"):
            return ("run", parts)
        flags = [tok for tok in parts if tok.startswith("-")]
        return ("run", [py_match.group(1), *flags])

    # Single known model name typed directly -> estimate can-i-run
    m = _MODEL_TOKEN_RE.fullmatch(text)
    if m:
        return ("can", [m.group(1)])

    return ("unknown", [text])


def _print_banner(console, device_index: int, lang: str) -> None:
    try:
        rep = scan_gpu(device_index=device_index)
        d = rep.device
        gpu_line = t(
            "shell_gpu_bar",
            lang,
            name=d.name,
            free=d.free_mb / 1024.0,
            total=d.total_mb / 1024.0,
            reclaim=rep.reclaimable_mb,
        )
    except Exception:
        gpu_line = "GPU ready"

    body = (
        f"[bold cyan]gpudoc[/] [dim]v{__version__}[/]  —  {t('shell_subtitle', lang)}\n"
        f"[green]{gpu_line}[/]\n"
        f"[dim]{t('shell_hints', lang)}[/]"
    )
    console.print(Panel(body, border_style="cyan"))


def run_interactive_shell(device_index: int = 0, lang: str = "zh") -> None:
    """Launch Agent-style interactive slash/natural-language REPL."""
    console = make_console()
    cur_lang = lang
    _print_banner(console, device_index=device_index, lang=cur_lang)

    while True:
        try:
            raw = console.input("[bold cyan]gpudoc › [/]")
        except (EOFError, KeyboardInterrupt):
            console.print(f"\n[dim]{t('shell_bye', cur_lang)}[/]")
            break

        intent, args = parse_shell_input(raw)
        if intent == "noop":
            continue
        if intent == "exit":
            console.print(f"[dim]{t('shell_bye', cur_lang)}[/]")
            break
        if intent == "help":
            console.print(
                Panel(
                    Text(t("shell_help_body", cur_lang)),
                    title=t("shell_help_title", cur_lang),
                    border_style="blue",
                )
            )
            continue
        if intent == "lang":
            if args and args[0].lower() in ("zh", "en"):
                cur_lang = args[0].lower()
            else:
                cur_lang = "en" if cur_lang == "zh" else "zh"
            console.print(f"[green]Language -> {cur_lang}[/]")
            continue

        try:
            if intent == "scan":
                if "--all" in args:
                    render_scan_all(scan_all_gpus(), console, lang=cur_lang)
                else:
                    render_scan(scan_gpu(device_index=device_index), console, lang=cur_lang)
            elif intent == "ui":
                from gpudoc.tui import run_tui

                run_tui(device_index=device_index, lang=cur_lang, once=("--once" in args))
            elif intent == "watch":
                from rich.live import Live

                from gpudoc.render import build_watch_live_panel
                from gpudoc.scanner import get_gpu_info
                from gpudoc.watcher import watch_gpu

                dur = 5.0
                if args:
                    try:
                        dur = float(args[0])
                    except ValueError:
                        dur = 5.0
                info = get_gpu_info(device_index=device_index)
                with Live(
                    build_watch_live_panel(info.name, info.total_mb, [], duration=dur, lang=cur_lang),
                    console=console,
                    refresh_per_second=4,
                    transient=True,
                ) as live:
                    w_rep = watch_gpu(
                        device_index=device_index,
                        duration=dur,
                        interval=0.5,
                        on_sample=lambda _s, arr: live.update(
                            build_watch_live_panel(info.name, info.total_mb, arr, duration=dur, lang=cur_lang)
                        ),
                    )
                render_watch(w_rep, console, lang=cur_lang)
            elif intent == "doctor":
                from gpudoc.watcher import watch_gpu

                render_scan(scan_gpu(device_index=device_index), console, lang=cur_lang)
                w_rep = watch_gpu(device_index=device_index, duration=3.0, interval=0.5)
                render_watch(w_rep, console, lang=cur_lang)
            elif intent == "can":
                if not args:
                    console.print("[yellow]Usage: /can <model_name> (e.g. /can qwen2.5-7b)[/]")
                    continue
                from gpudoc.estimator import estimate_can_i_run

                cir = estimate_can_i_run(args[0], device_index=device_index, allow_network=("--offline" not in args))
                render_can_i_run(cir, console, lang=cur_lang)
            elif intent == "clean":
                from gpudoc.booster import clean_vram

                c_rep = clean_vram(device_index=device_index, dry_run=("--dry-run" in args))
                render_clean(c_rep, console, lang=cur_lang)
            elif intent == "bench":
                from gpudoc.benchmark import run_benchmark

                with console.status(t("bench_spinner", cur_lang), spinner="dots"):
                    b_rep = run_benchmark(device_index=device_index, quick=True, save_cache=True)
                render_benchmark(b_rep, console, lang=cur_lang)
            elif intent == "fit":
                if not args:
                    console.print("[yellow]Usage: /fit resnet50|gpt2_small|vit_b_16|path/to/file.py:fn[/]")
                    continue
                from gpudoc.presets import PRESETS, get_preset, load_custom_target
                from gpudoc.profiler import diagnose

                target = args[0]
                spec = get_preset(target) if target.lower() in PRESETS else load_custom_target(target)
                with console.status(t("fit_spinner", cur_lang, msg=spec.name), spinner="dots") as status:
                    f_rep = diagnose(
                        spec,
                        device_index=device_index,
                        max_batch_size=64,
                        on_progress=lambda ev, kw: status.update(
                            t(f"fit_prog_{ev}" if ev in ("scan", "probe", "hotspots", "bench") else "fit_spinner", cur_lang, msg=ev, **kw)
                        ),
                    )
                render_diagnosis(f_rep, console, lang=cur_lang)
            elif intent in ("run", "boost"):
                if not args:
                    console.print("[yellow]Usage: /run <script.py> [args...][/]")
                    continue
                from gpudoc.runner import run_monitored

                r_rep = run_monitored(args, device_index=device_index, boost=(intent == "boost"))
                render_run_report(r_rep, console, lang=cur_lang)
            elif intent == "fix":
                if not args:
                    console.print("[yellow]Usage: /fix <script.py> [--apply] [--verify][/]")
                    continue
                from gpudoc.fixer import fix_script

                fx_rep = fix_script(
                    args[0],
                    apply=("--apply" in args),
                    verify=("--verify" in args),
                    device_index=device_index,
                    lang=cur_lang,
                )
                render_fix_report(fx_rep, console, lang=cur_lang)
            elif intent == "trace":
                if not args:
                    console.print("[yellow]Usage: /trace <script.py> [args...][/]")
                    continue
                from gpudoc.tracer import run_trace

                tr_rep = run_trace(args, device_index=device_index, lang=cur_lang)
                render_trace_report(tr_rep, console, lang=cur_lang)
            elif intent == "shield":
                if not args:
                    console.print("[yellow]Usage: /shield <script.py> [args...][/]")
                    continue
                from gpudoc.shield import run_shielded

                sh_rep = run_shielded(args, device_index=device_index, lang=cur_lang)
                render_shield_report(sh_rep, console, lang=cur_lang)
            elif intent == "launch":
                if not args:
                    console.print("[yellow]Usage: /launch <model_name> (e.g. /launch qwen2.5-7b)[/]")
                    continue
                from gpudoc.launcher import build_launch_plan

                lp_rep = build_launch_plan(
                    args[0],
                    device_index=device_index,
                    boost=("--boost" in args),
                    allow_network=("--offline" not in args),
                    lang=cur_lang,
                )
                render_launch_plan(lp_rep, console, lang=cur_lang)
            elif intent == "serve":
                console.print(f"[bold cyan]{t('serve_banner', cur_lang, host='127.0.0.1', port=8765)}[/]")
                from gpudoc.server import serve_dashboard

                serve_dashboard(lang=cur_lang)
            elif intent == "mcp":
                import json

                from gpudoc.mcp_server import get_mcp_client_config

                console.print(json.dumps(get_mcp_client_config(), indent=2, ensure_ascii=False))
            else:
                console.print(f"[yellow]{t('shell_unknown', cur_lang, raw=raw.strip())}[/]")
        except Exception as exc:
            console.print(f"[red]Error: {exc}[/]")
