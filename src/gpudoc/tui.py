"""Full-screen interactive GPU cockpit TUI (`gpudoc ui`)."""

from __future__ import annotations

import sys
import time
from typing import Optional

import psutil
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from gpudoc import __version__
from gpudoc.booster import control_wallpaper_engine, find_wallpaper_engine_exe, unload_ollama_models
from gpudoc.i18n import get_process_hint, t
from gpudoc.render import make_bar, make_console, make_sparkline
from gpudoc.scanner import (
    ScanReport,
    get_gpu_count,
    get_throttle_reasons,
    group_processes,
    scan_gpu,
)
from gpudoc.watcher import _read_nvml_sample


def _read_key_nonblocking() -> Optional[str]:
    """Read a single keypress without blocking across Windows & POSIX."""
    if sys.platform == "win32":
        import msvcrt

        if not msvcrt.kbhit():
            return None
        ch = msvcrt.getwch()
        if ch in ("\x00", "\xe0"):
            ext = msvcrt.getwch()
            return {"H": "UP", "P": "DOWN"}.get(ext)
        return ch
    else:
        import select

        if not select.select([sys.stdin], [], [], 0)[0]:
            return None
        ch = sys.stdin.read(1)
        if ch == "\x1b":
            if select.select([sys.stdin], [], [], 0.02)[0]:
                seq = sys.stdin.read(2)
                return {"[A": "UP", "[B": "DOWN"}.get(seq)
        return ch


def build_cockpit_layout(
    scan_rep: ScanReport,
    util_hist: list[float],
    sm_clock: Optional[int],
    host_cpu: float,
    host_ram: float,
    throttles: list[str],
    selected_idx: int,
    grouped: bool,
    lang: str,
    toast: str,
    confirm_pid: Optional[int] = None,
    confirm_name: str = "",
    console_width: int = 120,
) -> tuple[Layout, list[tuple[int, str, str]]]:
    """Build full-screen Rich Layout and return ``(layout, selectable_rows)``."""
    d = scan_rep.device
    gpu_count = get_gpu_count()
    layout = Layout()
    layout.split_column(
        Layout(name="top", size=3),
        Layout(name="mid", size=8),
        Layout(name="procs", ratio=1),
        Layout(name="footer", size=3),
    )
    layout["mid"].split_row(Layout(name="gpu_card", ratio=3), Layout(name="host_card", ratio=2))

    # Top bar
    gpu_tabs = " ".join(
        f"[bold black on cyan] GPU {i} [/]" if i == d.index else f"[dim] GPU {i} [/]"
        for i in range(gpu_count)
    )
    top_txt = f"[bold cyan]{t('ui_title', lang)}[/] (v{__version__})    {gpu_tabs}    [dim]Lang: {lang}[/]"
    layout["top"].update(Panel(top_txt, border_style="cyan"))

    # Upper left: GPU telemetry
    cur_util = util_hist[-1] if util_hist else (d.utilization_pct or 0.0)
    vram_ratio = d.used_mb / max(d.total_mb, 1.0)
    spark = make_sparkline(util_hist, max_val=100.0, width=28)
    temp_s = f"{d.temperature_c:.0f}C" if d.temperature_c is not None else "N/A"
    clk_s = f"{sm_clock} MHz" if sm_clock is not None else "N/A"
    pwr_s = f"{d.power_draw_w:.0f}/{d.power_limit_w:.0f}W" if d.power_draw_w and d.power_limit_w else "N/A"

    gpu_body = (
        f"[bold]{d.name}[/] ({d.driver_model})\n"
        f"GPU  {make_bar(cur_util / 100.0, 18)} [bold]{cur_util:5.1f}%[/]  [cyan]{spark}[/]\n"
        f"VRAM {make_bar(vram_ratio, 18)} [bold]{d.used_mb:.0f}/{d.total_mb:.0f} MiB[/] "
        f"(Free {d.free_mb:.0f} MiB)\n"
        f"[dim]Temp {temp_s} | Clock {clk_s} | Power {pwr_s} | Shared {scan_rep.total_shared_mb:.0f} MiB[/]"
    )
    layout["gpu_card"].update(Panel(gpu_body, title=f"GPU {d.index}", border_style="cyan"))

    # Upper right: Host + Throttles + Toast
    thr_txt = ", ".join(throttles) if throttles else t("ui_throttle_ok", lang)
    thr_col = "bold red" if throttles else "green"
    host_body = (
        f"CPU  {make_bar(host_cpu / 100.0, 14)} [bold]{host_cpu:5.1f}%[/]\n"
        f"RAM  {make_bar(host_ram / 100.0, 14)} [bold]{host_ram:5.1f}%[/]\n"
        f"{t('ui_throttle_label', lang)}[{thr_col}]{thr_txt}[/]\n"
        f"[yellow]{toast}[/]"
    )
    layout["host_card"].update(Panel(host_body, title=t("ui_host_title", lang), border_style="yellow"))

    # Lower: Interactive process table (adaptive for narrow 80-col terminals)
    compact_mode = console_width < 95
    show_note_col = console_width >= 90
    table = Table(expand=True, show_lines=False)
    table.add_column(" ", width=2, no_wrap=True)
    table.add_column(t("col_pids" if grouped else "col_pid", lang), justify="right", no_wrap=True)
    table.add_column(t("col_process", lang), style="bold", min_width=14, ratio=2, overflow="ellipsis")
    table.add_column(t("col_dedicated", lang), justify="right", no_wrap=True)
    table.add_column(t("col_shared", lang), justify="right", no_wrap=True)
    table.add_column(t("col_tag", lang), justify="center", no_wrap=True)
    if show_note_col:
        table.add_column(t("col_note", lang), style="dim", ratio=2, no_wrap=True, overflow="ellipsis")

    selectable: list[tuple[int, str, str]] = []
    if grouped:
        items = group_processes(scan_rep.processes)[:12]
        for idx, g in enumerate(items):
            selectable.append((g.pids[0], g.name, g.category))
            marker = "[bold cyan]>[/]" if idx == selected_idx else " "
            row_style = "on grey23" if idx == selected_idx else ""
            tag = t("tag_zombie" if g.suspected_zombie else f"tag_{g.category}", lang)
            row_cells = [
                marker,
                f"x{g.count}" if g.count > 1 else str(g.pids[0]),
                f"{g.name} (x{g.count})" if g.count > 1 else g.name,
                f"{g.dedicated_mb:.1f} MiB",
                f"{g.shared_mb:.1f} MiB",
                tag,
            ]
            if show_note_col:
                row_cells.append(get_process_hint(g.name, g.category, g.hint, g.dedicated_mb, g.suspected_zombie, lang))
            table.add_row(*row_cells, style=row_style)
    else:
        items_raw = scan_rep.processes[:12]
        for idx, p in enumerate(items_raw):
            selectable.append((p.pid, p.name, p.category))
            marker = "[bold cyan]>[/]" if idx == selected_idx else " "
            row_style = "on grey23" if idx == selected_idx else ""
            tag = t("tag_zombie" if p.suspected_zombie else f"tag_{p.category}", lang)
            row_cells = [
                marker,
                str(p.pid),
                p.name,
                f"{p.dedicated_mb:.1f} MiB",
                f"{p.shared_mb:.1f} MiB",
                tag,
            ]
            if show_note_col:
                row_cells.append(get_process_hint(p.name, p.category, p.hint, p.dedicated_mb, p.suspected_zombie, lang))
            table.add_row(*row_cells, style=row_style)

    if not selectable:
        empty_cells = [" ", "-", t("scan_empty", lang), "-", "-", "-"]
        if show_note_col:
            empty_cells.append("-")
        table.add_row(*empty_cells)

    layout["procs"].update(Panel(table, title=t("scan_table_title" if grouped else "scan_table_title_raw", lang, top=12)))

    # Footer
    if confirm_pid is not None:
        footer_renderable = Text(t("ui_confirm_kill", lang, pid=confirm_pid, name=confirm_name), style="bold red")
        f_border = "red"
    else:
        footer_key = "ui_keys_compact" if compact_mode else "ui_keys"
        footer_renderable = Text(t(footer_key, lang), style="dim")
        f_border = "blue"
    layout["footer"].update(Panel(footer_renderable, border_style=f_border))
    return layout, selectable


def run_tui(device_index: int = 0, lang: str = "zh", once: bool = False) -> None:
    """Launch interactive cockpit TUI (or render one frame and exit if ``once=True``)."""
    console = make_console()
    psutil.cpu_percent(interval=None)
    util_hist: list[float] = []
    selected_idx = 0
    grouped = True
    cur_lang = lang
    cur_dev = device_index
    wallpaper_paused = False
    toast = ""
    confirm_pid: Optional[int] = None
    confirm_name = ""

    def _sample_layout():
        nonlocal selected_idx
        rep = scan_gpu(device_index=cur_dev)
        gpu_u, _m, _u, _t, _p, sm_clk = _read_nvml_sample(cur_dev)
        util_hist.append(gpu_u)
        if len(util_hist) > 40:
            util_hist.pop(0)
        throttles = get_throttle_reasons(cur_dev)
        host_cpu = float(psutil.cpu_percent(interval=None))
        host_ram = float(psutil.virtual_memory().percent)
        layout, selectable = build_cockpit_layout(
            rep,
            util_hist,
            sm_clk,
            host_cpu,
            host_ram,
            throttles,
            selected_idx,
            grouped,
            cur_lang,
            toast,
            confirm_pid=confirm_pid,
            confirm_name=confirm_name,
            console_width=console.width,
        )
        if selectable:
            selected_idx = max(0, min(selected_idx, len(selectable) - 1))
        else:
            selected_idx = 0
        return layout, selectable

    if once:
        layout, _ = _sample_layout()
        console.print(layout)
        return

    posix_old_settings = None
    if sys.platform != "win32" and sys.stdin.isatty():
        import termios
        import tty

        posix_old_settings = termios.tcgetattr(sys.stdin)
        tty.setcbreak(sys.stdin.fileno())

    try:
        init_layout, selectable = _sample_layout()
        with Live(init_layout, console=console, screen=True, refresh_per_second=4) as live:
            last_refresh = time.perf_counter()
            while True:
                key = _read_key_nonblocking()
                if key is not None:
                    low = key.lower()
                    if confirm_pid is not None:
                        if low == "y":
                            try:
                                psutil.Process(confirm_pid).terminate()
                                toast = f"Terminated PID {confirm_pid}"
                            except Exception as exc:
                                toast = f"Failed: {exc}"
                        else:
                            toast = "Cancelled"
                        confirm_pid = None
                        confirm_name = ""
                    elif low == "q":
                        break
                    elif key == "UP" or low == "k":
                        selected_idx = max(0, selected_idx - 1)
                    elif key == "DOWN" or low == "j":
                        selected_idx = min(max(len(selectable) - 1, 0), selected_idx + 1)
                    elif low == "g":
                        grouped = not grouped
                        toast = f"Grouped={grouped}"
                    elif low == "l":
                        cur_lang = "en" if cur_lang == "zh" else "zh"
                        toast = f"Lang={cur_lang}"
                    elif low == "u":
                        acts = unload_ollama_models(dry_run=False)
                        toast = f"Ollama unloaded ({len(acts)})" if acts else "No Ollama models loaded"
                    elif low == "p":
                        exe = find_wallpaper_engine_exe()
                        if exe:
                            action = "play" if wallpaper_paused else "pause"
                            control_wallpaper_engine(action, exe=exe, dry_run=False)
                            wallpaper_paused = not wallpaper_paused
                            toast = f"Wallpaper {action}d"
                        else:
                            toast = "Wallpaper Engine not running"
                    elif low == "x" and selectable:
                        pid, pname, pcat = selectable[selected_idx]
                        if pcat == "system_essential":
                            toast = f"Blocked: {pname} is system_essential"
                        else:
                            confirm_pid = pid
                            confirm_name = pname
                    elif key.isdigit():
                        idx = int(key)
                        if idx < get_gpu_count():
                            cur_dev = idx
                            util_hist.clear()
                            toast = f"Switched to GPU {cur_dev}"
                    layout, selectable = _sample_layout()
                    live.update(layout)

                now = time.perf_counter()
                if now - last_refresh >= 1.0:
                    layout, selectable = _sample_layout()
                    live.update(layout)
                    last_refresh = now
                time.sleep(0.08)
    except KeyboardInterrupt:
        pass
    finally:
        if posix_old_settings is not None:
            import termios

            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, posix_old_settings)
