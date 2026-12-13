"""Polished bilingual Rich terminal dashboards for gpudoc v0.2."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Optional

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from gpudoc.i18n import get_process_hint, t
from gpudoc.scanner import ScanReport, cap_reclaimable_mb, group_processes
from gpudoc.watcher import WatchReport, WatchSample

if TYPE_CHECKING:
    from gpudoc.benchmark import HardwareBenchmark
    from gpudoc.booster import CleanReport
    from gpudoc.estimator import CanIRunReport
    from gpudoc.fixer import DirFixReport, FixReport
    from gpudoc.launcher import LaunchPlanReport
    from gpudoc.profiler import DiagnosisReport, Prescription
    from gpudoc.runner import RunReport
    from gpudoc.shield import ShieldReport
    from gpudoc.tracer import TraceReport

_CATEGORY_STYLE = {
    "reclaimable_high": ("tag_reclaimable_high", "bold red"),
    "reclaimable_app": ("tag_reclaimable_app", "yellow"),
    "ai_compute": ("tag_ai_compute", "bold cyan"),
    "system_essential": ("tag_system_essential", "dim"),
    "other": ("tag_other", "white"),
}

_SEVERITY_STYLE = {
    "CRITICAL": "bold red",
    "WARN": "bold yellow",
    "INFO": "cyan",
    "OK": "bold green",
}

_SPARK_BLOCKS = "▁▂▃▄▅▆▇█"


def make_console() -> Console:
    """Create Console without soft_wrap so Rich Panels/Tables wrap cleanly without clipping."""
    return Console(highlight=False)


def make_bar(ratio: float, width: int = 20, color: Optional[str] = None) -> str:
    """Render a compact visual progress bar."""
    clamped = max(0.0, min(1.0, float(ratio)))
    filled = int(round(clamped * width))
    empty = width - filled
    if color is None:
        color = "red" if clamped >= 0.85 else ("yellow" if clamped >= 0.60 else "green")
    return f"[{color}]{'█' * filled}[/][dim]{'░' * empty}[/]"


def make_sparkline(values: list[float], max_val: float = 100.0, width: int = 24) -> str:
    """Render a compact terminal waveform sparkline."""
    if not values:
        return ""
    tail = values[-width:]
    denom = max(float(max_val), 1e-6)
    chars: list[str] = []
    for v in tail:
        idx = int(round(max(0.0, min(1.0, float(v) / denom)) * (len(_SPARK_BLOCKS) - 1)))
        chars.append(_SPARK_BLOCKS[idx])
    return "".join(chars)


def _localized_scan_tips(report: ScanReport, lang: str) -> list[str]:
    tips: list[str] = []
    zombies = [p for p in report.processes if p.suspected_zombie]
    if zombies:
        items = ", ".join(f"PID {p.pid} ({p.dedicated_mb:.0f} MB)" for p in zombies[:3])
        tips.append(t("tip_zombie", lang, items=items))

    total_h = 0.0
    reclaim_high = [p for p in report.processes if p.category == "reclaimable_high"]
    if reclaim_high:
        names = ", ".join(sorted({p.name for p in reclaim_high})[:4])
        total_h = cap_reclaimable_mb(sum(p.dedicated_mb for p in reclaim_high), report.device.used_mb)
        tips.append(t("tip_assassin", lang, names=names, mb=total_h))

    reclaim_app = [p for p in report.processes if p.category == "reclaimable_app"]
    if reclaim_app:
        raw_a = sum(p.dedicated_mb for p in reclaim_app)
        app_cap = max(0.0, report.device.used_mb - total_h) if report.device.used_mb > 0.0 else 0.0
        total_a = cap_reclaimable_mb(raw_a, app_cap) if report.device.used_mb > 0.0 else round(raw_a, 1)
        if total_a >= 100.0:
            names = ", ".join(sorted({p.name for p in reclaim_app})[:4])
            tips.append(t("tip_app", lang, names=names, mb=total_a))

    spilled = [p for p in report.processes if p.shared_mb >= 256.0 and p.category == "ai_compute"]
    if spilled:
        tips.append(t("tip_spill", lang, mb=sum(p.shared_mb for p in spilled)))

    if report.device.utilization_pct is not None and report.device.utilization_pct >= 20.0 and not any(
        p.category == "ai_compute" for p in report.processes
    ):
        tips.append(t("tip_idle_util", lang, util=report.device.utilization_pct))

    if not tips:
        tips.append(t("tip_clean", lang))
    return tips


def render_scan(
    report: ScanReport,
    console: Console,
    top: int = 8,
    show_cmd: bool = False,
    grouped: bool = True,
    lang: str = "zh",
    verbose: bool = False,
) -> None:
    d = report.device
    used_ratio = d.used_mb / max(d.total_mb, 1.0)
    used_pct = used_ratio * 100.0
    util_str = f"{d.utilization_pct:.0f}%" if d.utilization_pct is not None else "N/A"
    temp_str = f"{d.temperature_c:.0f}C" if d.temperature_c is not None else "N/A"
    pwr_str = (
        f"{d.power_draw_w:.0f}W / {d.power_limit_w:.0f}W"
        if d.power_draw_w is not None and d.power_limit_w is not None
        else "N/A"
    )

    free_gb = d.free_mb / 1024.0
    verdict = (
        t("scan_verdict_reclaim", lang, free_gb=free_gb, free_mb=d.free_mb, reclaim=report.reclaimable_mb)
        if report.reclaimable_mb >= 80.0
        else t("scan_verdict_clean", lang, free_gb=free_gb, free_mb=d.free_mb)
    )

    bar = make_bar(used_ratio, width=22)
    header = (
        f"[bold cyan]{t('scan_gpu_line', lang, idx=d.index, name=d.name, model=d.driver_model, drv=d.driver_version)}[/]\n"
        f"{bar}  {t('scan_vram_bar', lang, used=d.used_mb, total=d.total_mb, pct=used_pct, free=d.free_mb)}\n"
        f"{t('scan_hw_line', lang, util=util_str, temp=temp_str, pwr=pwr_str)}\n"
        f"[bold green]{verdict}[/]"
    )
    console.print(Panel(header, title=t("scan_title", lang), border_style="cyan"))

    limit = top if not verbose else max(top, 20)
    use_grouped = grouped and not show_cmd
    title_key = "scan_table_title" if use_grouped else "scan_table_title_raw"
    table = Table(title=t(title_key, lang, top=limit), show_lines=False, expand=True)
    table.add_column(t("col_pids" if use_grouped else "col_pid", lang), justify="right", style="dim", no_wrap=True)
    if show_cmd:
        table.add_column(t("col_user", lang), style="dim", max_width=12, overflow="ellipsis")
    table.add_column(t("col_process", lang), style="bold", min_width=12, ratio=2, overflow="ellipsis")
    table.add_column(t("col_dedicated", lang), justify="right", no_wrap=True)
    table.add_column(t("col_shared", lang), justify="right", no_wrap=True)
    table.add_column(t("col_tag", lang), justify="center", no_wrap=True)
    table.add_column(t("col_note", lang), style="dim", min_width=14, ratio=3, overflow="fold")

    if use_grouped:
        groups = group_processes(report.processes)[:limit]
        for grp in groups:
            if grp.suspected_zombie:
                tag_key, tag_style = ("tag_zombie", "bold magenta")
            else:
                tag_key, tag_style = _CATEGORY_STYLE.get(grp.category, ("tag_other", "white"))
            ded_style = "bold red" if grp.category == "reclaimable_high" else "white"
            pid_col = f"x{grp.count}" if grp.count > 1 else str(grp.pids[0])
            name_col = f"{grp.name} (x{grp.count})" if grp.count > 1 else grp.name
            note = get_process_hint(grp.name, grp.category, grp.hint, grp.dedicated_mb, grp.suspected_zombie, lang)
            if report.device.used_mb > 0 and grp.dedicated_mb > report.device.used_mb:
                note += "（WDDM 虚拟提交值）" if lang == "zh" else " (WDDM virtual commit)"
            table.add_row(
                pid_col,
                name_col,
                f"[{ded_style}]{grp.dedicated_mb:.1f} MiB[/]",
                f"{grp.shared_mb:.1f} MiB",
                f"[{tag_style}]{t(tag_key, lang)}[/]",
                note,
            )
        has_rows = bool(groups)
    else:
        rows = report.processes[:limit]
        for proc in rows:
            if proc.suspected_zombie:
                tag_key, tag_style = ("tag_zombie", "bold magenta")
            else:
                tag_key, tag_style = _CATEGORY_STYLE.get(proc.category, ("tag_other", "white"))
            ded_style = "bold red" if proc.category == "reclaimable_high" else "white"
            if show_cmd and proc.cmdline and not proc.suspected_zombie:
                note = proc.cmdline
            else:
                note = get_process_hint(
                    proc.name, proc.category, proc.hint, proc.dedicated_mb, proc.suspected_zombie, lang
                )
            if report.device.used_mb > 0 and proc.dedicated_mb > report.device.used_mb:
                note += "（WDDM 虚拟提交值）" if lang == "zh" else " (WDDM virtual commit)"
            row = [str(proc.pid)]
            if show_cmd:
                row.append(proc.username or "-")
            row.extend(
                [
                    proc.name,
                    f"[{ded_style}]{proc.dedicated_mb:.1f} MiB[/]",
                    f"{proc.shared_mb:.1f} MiB",
                    f"[{tag_style}]{t(tag_key, lang)}[/]",
                    note,
                ]
            )
            table.add_row(*row)
        has_rows = bool(rows)

    if not has_rows:
        empty = ["-", t("scan_empty", lang), "-", "-", "-", "-"]
        if show_cmd:
            empty.insert(1, "-")
        table.add_row(*empty)

    console.print(table)

    summary = t(
        "scan_reclaim_summary",
        lang,
        reclaim=report.reclaimable_mb,
        high=report.reclaimable_high_mb,
        shared=report.total_shared_mb,
    )
    tips = _localized_scan_tips(report, lang)
    tips_text = "\n".join(f" • {tip}" for tip in tips)
    console.print(
        Panel(
            f"[bold]{summary}[/]\n\n{tips_text}",
            title=t("scan_action_title", lang),
            border_style="yellow",
        )
    )


def render_scan_all(
    reports: list[ScanReport],
    console: Console,
    top: int = 8,
    show_cmd: bool = False,
    grouped: bool = True,
    lang: str = "zh",
    verbose: bool = False,
) -> None:
    if not reports:
        console.print("[red]No GPUs detected.[/]")
        return

    overview = Table(title=t("scan_all_title", lang), expand=True)
    overview.add_column(t("col_gpu", lang), justify="right", style="bold cyan", no_wrap=True)
    overview.add_column(t("col_name", lang), style="bold")
    overview.add_column(t("col_free", lang), justify="right", no_wrap=True)
    overview.add_column(t("col_used_total", lang), justify="right", no_wrap=True)
    overview.add_column(t("col_util", lang), justify="right", no_wrap=True)
    overview.add_column(t("col_temp", lang), justify="right", no_wrap=True)
    overview.add_column(t("col_procs", lang), justify="right", no_wrap=True)

    best_report = max(reports, key=lambda r: (r.device.free_mb, -(r.device.utilization_pct or 0.0)))
    for rep in reports:
        d = rep.device
        zombies = sum(1 for p in rep.processes if p.suspected_zombie)
        z_str = (
            f"{len(rep.processes)} ([bold magenta]{zombies} {t('tag_zombie', lang)}[/])"
            if zombies
            else str(len(rep.processes))
        )
        mark = "*" if d.index == best_report.device.index else " "
        overview.add_row(
            f"{mark}{d.index}",
            d.name,
            f"[bold green]{d.free_mb:.0f} MiB[/]",
            f"{d.used_mb:.0f} / {d.total_mb:.0f} MiB",
            f"{d.utilization_pct:.0f}%" if d.utilization_pct is not None else "N/A",
            f"{d.temperature_c:.0f}C" if d.temperature_c is not None else "N/A",
            z_str,
        )

    console.print(overview)
    console.print(
        f"[bold green]{t('recommended_gpu', lang, idx=best_report.device.index, name=best_report.device.name, free=best_report.device.free_mb)}[/]\n"
    )
    for rep in reports:
        render_scan(rep, console, top=top, show_cmd=show_cmd, grouped=grouped, lang=lang, verbose=verbose)


def build_watch_live_panel(
    device_name: str,
    total_mb: float,
    samples: list[WatchSample],
    duration: float,
    lang: str = "zh",
) -> Panel:
    """Build a crisp real-time telemetry panel for Rich Live."""
    if not samples:
        return Panel("...", title=t("watch_live_title", lang), border_style="cyan")

    cur = samples[-1]
    gpu_bar = make_bar(cur.gpu_util_pct / 100.0, width=20)
    vram_bar = make_bar(cur.vram_used_mb / max(total_mb, 1.0), width=20)
    spark = make_sparkline([s.gpu_util_pct for s in samples], max_val=100.0, width=28)

    temp_s = f"{cur.temp_c:.0f}C" if cur.temp_c is not None else "N/A"
    clk_s = f"{cur.sm_clock_mhz} MHz" if cur.sm_clock_mhz is not None else "N/A"
    delta_vram = cur.vram_used_mb - samples[0].vram_used_mb

    hint_line = (
        t("watch_live_hint_cont", lang, elapsed=cur.t_sec)
        if duration <= 0.0
        else t("watch_live_hint_timed", lang, elapsed=min(cur.t_sec, duration), total=duration)
    )

    body = (
        f"[bold cyan]{device_name}[/]  |  [dim]{hint_line}[/]\n\n"
        f"{t('watch_live_gpu', lang)} {gpu_bar}  [bold]{cur.gpu_util_pct:5.1f}%[/]   "
        f"{t('watch_live_trend', lang)} [cyan]{spark}[/]\n"
        f"{t('watch_live_mem', lang)} {vram_bar}  [bold]{cur.vram_used_mb:6.0f} / {total_mb:.0f} MiB[/] "
        f"({delta_vram:+.1f} MiB)\n\n"
        f"[dim]{t('watch_live_meta', lang, temp=temp_s, clk=clk_s, cpu=cur.host_cpu_pct, n=len(samples))}[/]"
    )
    return Panel(body, title=t("watch_live_title", lang), border_style="cyan")


def render_watch(report: WatchReport, console: Console, lang: str = "zh") -> None:
    """Render final live GPU & host slowdown diagnosis in localized natural language."""
    temp_str = f"{report.avg_temp_c:.1f}C (max {report.max_temp_c:.0f}C)" if report.avg_temp_c is not None else "N/A"
    clk_str = f"{report.avg_sm_clock_mhz:.0f} MHz" if report.avg_sm_clock_mhz is not None else "N/A"
    scope = (
        t("watch_header_scope_pid", lang, pid=report.watched_pid)
        if report.watched_pid is not None
        else t("watch_header_scope_all", lang)
    )

    spark = make_sparkline([s.gpu_util_pct for s in report.samples], max_val=100.0, width=30)
    line1 = t("watch_summary_1", lang, idx=report.device_index, name=report.device_name, dur=report.duration_s, n=report.sample_count, scope=scope)
    line2 = t("watch_summary_2", lang, avg=report.avg_gpu_util, min=report.min_gpu_util, max=report.max_gpu_util, idle=report.low_util_ratio * 100.0, mem=report.avg_mem_util)
    line3 = t("watch_summary_3", lang, start=report.vram_start_mb, end=report.vram_end_mb, delta=report.vram_delta_mb, clk=clk_str, temp=temp_str, cpu=report.avg_host_cpu_pct)

    header = f"[bold cyan]{line1}[/]\n{line2}  [cyan]{spark}[/]\n{line3}"
    console.print(Panel(header, title=t("watch_title", lang), border_style="cyan"))

    if report.throttle_counts:
        t_table = Table(title=t("watch_throttle_title", lang), expand=True)
        t_table.add_column(t("col_reason", lang), style="bold yellow")
        t_table.add_column(t("col_samples", lang), justify="right")
        for reason, cnt in sorted(report.throttle_counts.items(), key=lambda kv: -kv[1]):
            t_table.add_row(reason, f"{cnt} / {report.sample_count}")
        console.print(t_table)

    if report.contenders:
        c_table = Table(title=t("watch_contender_title", lang), expand=True)
        c_table.add_column(t("col_pid", lang), justify="right", style="dim", no_wrap=True)
        c_table.add_column(t("col_process", lang), style="bold")
        c_table.add_column(t("col_user", lang), style="dim")
        c_table.add_column(t("col_cpu_pct", lang), justify="right", no_wrap=True)
        for c in report.contenders:
            c_table.add_row(str(c.pid), c.name, c.username or "-", f"{c.cpu_pct:.1f}%")
        console.print(c_table)

    f_lines: list[str] = []
    for f in report.findings:
        sev_style = _SEVERITY_STYLE.get(f.severity, "white")
        code = f.code
        meta = dict(f.meta or {})
        if code == "IDLE_GPU":
            suffix = "COMPUTE" if meta.get("has_compute") else "NO_COMPUTE"
            title = t(f"wf_IDLE_GPU_{suffix}_title", lang, **meta) if meta else f.title
            detail = t(f"wf_IDLE_GPU_{suffix}_detail", lang, **meta) if meta else f.detail
            fix = t(f"wf_IDLE_GPU_{suffix}_fix", lang, **meta) if meta else f.fix
        else:
            title = t(f"wf_{code}_title", lang, **meta) if meta else f.title
            detail = t(f"wf_{code}_detail", lang, **meta) if meta else f.detail
            fix = t(f"wf_{code}_fix", lang, **meta) if meta else f.fix

        f_lines.append(f"[{sev_style}][{f.severity}] {title}[/]")
        f_lines.append(f"  {detail}")
        f_lines.append(f"  [green]{t('watch_fix_label', lang)}[/]{fix}")
        f_lines.append("")

    console.print(Panel("\n".join(f_lines).rstrip(), title=t("watch_findings_title", lang), border_style="yellow"))


def render_benchmark(bench: HardwareBenchmark, console: Console, lang: str = "zh") -> None:
    mode = t("bench_mode_quick", lang) if bench.quick else t("bench_mode_std", lang)
    info = t(
        "bench_summary",
        lang,
        name=bench.device_name,
        cc=bench.compute_capability,
        mode=mode,
        bw=bench.vram_bw_gbs,
        page=bench.pcie_pageable_gbs,
        pin=bench.pcie_pinned_gbs,
    )
    console.print(Panel(info, title=t("bench_title", lang), border_style="cyan"))

    table = Table(title=t("bench_table_title", lang), expand=True)
    table.add_column(t("col_precision", lang), style="bold", no_wrap=True)
    table.add_column(t("col_tflops", lang), justify="right", no_wrap=True)
    table.add_column(t("col_ridge", lang), justify="right", no_wrap=True)
    table.add_column(t("col_interp", lang), style="dim", overflow="fold")

    for p in bench.precisions:
        interp = t("bench_interp_low", lang) if p.ridge_point_flops_per_byte < 80 else t("bench_interp_high", lang)
        table.add_row(
            p.precision.upper(),
            f"[bold green]{p.tflops:.2f} TFLOPS[/]",
            f"{p.ridge_point_flops_per_byte:.1f} FLOPs/Byte",
            interp,
        )
    console.print(table)


def _format_prescription(p: Prescription, lang: str) -> tuple[str, str, str]:
    meta = dict(p.meta or {})
    code = p.code
    if code == "RECLAIM":
        return (
            t("rx_RECLAIM_title", lang, **meta),
            t("rx_RECLAIM_impact", lang, **meta),
            t("rx_RECLAIM_detail", lang, **meta),
        )
    if code == "AMP":
        return (
            t("rx_AMP_title", lang, **meta),
            t("rx_AMP_impact", lang, **meta),
            t("rx_AMP_detail", lang, **meta),
        )
    if code == "FIT_NON_FP32":
        return (
            t("rx_FIT_NON_FP32_title", lang, **meta),
            t("rx_FIT_NON_FP32_impact", lang, **meta),
            t("rx_FIT_NON_FP32_detail", lang, **meta),
        )
    if code == "ACCUM":
        return (
            t("rx_ACCUM_title", lang, **meta),
            t("rx_ACCUM_impact", lang, **meta),
            t("rx_ACCUM_detail", lang, **meta),
        )
    if code == "CKPT":
        ckpt_bs = meta.get("ckpt_bs", 0)
        extra = t("rx_CKPT_extra", lang, bs=ckpt_bs) if ckpt_bs else ""
        return (
            t("rx_CKPT_title", lang, **meta),
            t("rx_CKPT_impact", lang, extra=extra, **meta),
            t("rx_CKPT_detail", lang, **meta),
        )
    if code == "FRAG":
        return (
            t("rx_FRAG_title", lang, **meta),
            t("rx_FRAG_impact", lang, **meta),
            t("rx_FRAG_detail", lang, **meta),
        )
    if code == "PINNED":
        return (
            t("rx_PINNED_title", lang, **meta),
            t("rx_PINNED_impact", lang, **meta),
            t("rx_PINNED_detail", lang, **meta),
        )
    return p.title, p.impact, p.detail


def _localized_bound_note(bound_reason: str, fallback: str, lang: str) -> str:
    mapping = {
        "capped": "note_capped",
        "budget_exceeded": "note_bound_budget",
        "cuda_oom": "note_bound_oom",
        "wddm_shared_spill": "note_bound_spill",
        "oom_b1": "note_oom_b1",
    }
    key = mapping.get(bound_reason)
    return t(key, lang) if key else fallback


def render_diagnosis(
    report: DiagnosisReport,
    console: Console,
    lang: str = "zh",
    verbose: bool = False,
) -> None:
    d = report.scan.device
    param_m = report.param_count / 1e6

    # 1. Top TL;DR Conclusion Card
    best = next((r for r in report.recipes if r.recipe == report.recommended_recipe and r.max_safe_batch > 0), None)
    fp32 = next((r for r in report.recipes if r.recipe == "fp32" and r.max_safe_batch > 0), None)
    if best is not None:
        speed_note = ""
        if fp32 is not None and best.recipe != "fp32" and fp32.samples_per_sec > 0:
            speed_note = t("fit_speed_vs_fp32", lang, x=best.samples_per_sec / fp32.samples_per_sec)
        accum_note = (
            t("fit_accum_note", lang, target=report.target_effective_batch, steps=report.recommended_grad_accum)
            if report.recommended_grad_accum > 1
            else ""
        )
        tldr = t(
            "fit_tldr_body",
            lang,
            recipe=best.label,
            bs=best.max_safe_batch,
            tps=best.samples_per_sec,
            speed_note=speed_note,
            res=best.peak_reserved_mb,
            budget=report.budget_mb,
            accum_note=accum_note,
        )
        tldr_border = "green"
    else:
        tldr = t("fit_tldr_oom", lang, budget=report.budget_mb)
        tldr_border = "red"

    console.print(Panel(tldr, title=t("fit_tldr_title", lang), border_style=tldr_border))

    header = t(
        "fit_header_line",
        lang,
        model=report.model_name,
        params=param_m,
        gpu=d.name,
        total=d.total_mb,
        free=d.free_mb,
        headroom=report.headroom_mb,
        budget=report.budget_mb,
        reclaim=report.scan.reclaimable_mb,
    )
    console.print(Panel(header, title=t("fit_header_title", lang), border_style="cyan"))

    # 2. Memory Anatomy
    if report.anatomy is not None:
        a = report.anatomy
        anat_table = Table(title=t("fit_anat_title", lang, bs=a.batch_size, recipe=a.recipe), expand=True)
        anat_table.add_column(t("col_component", lang), style="bold")
        anat_table.add_column(t("col_size", lang), justify="right", no_wrap=True)
        anat_table.add_column(t("col_share", lang), justify="right", no_wrap=True)

        denom = max(a.peak_reserved_mb, 1.0)
        rows = [
            (t("anat_params", lang), a.params_mb),
            (t("anat_grads", lang), a.gradients_mb),
            (t("anat_opt", lang), a.optimizer_mb),
            (t("anat_act", lang), a.activations_mb),
            (t("anat_frag", lang), a.fragmentation_mb),
        ]
        for label, val in rows:
            ratio = val / denom
            anat_table.add_row(
                label,
                f"{val:.1f} MiB",
                f"{make_bar(ratio, width=10)} {ratio * 100:4.1f}%",
            )
        anat_table.add_row(
            f"[bold]{t('anat_total', lang)}[/]",
            f"[bold]{a.peak_reserved_mb:.1f} MiB[/]",
            f"[bold]100.0%[/] ({t('anat_alloc_note', lang, alloc=a.peak_allocated_mb)})",
        )
        console.print(anat_table)

        if a.hotspots:
            top_k = 5 if verbose else 3
            hs_table = Table(title=t("fit_hotspot_title", lang, k=min(top_k, len(a.hotspots))), expand=True)
            hs_table.add_column(t("col_layer", lang), style="bold")
            hs_table.add_column(t("col_type", lang), style="dim", no_wrap=True)
            hs_table.add_column(t("col_shape", lang), no_wrap=True)
            hs_table.add_column(t("col_out_size", lang), justify="right", no_wrap=True)
            for h in a.hotspots[:top_k]:
                hs_table.add_row(h.name, h.module_type, h.output_shape, f"{h.activation_mb:.2f} MiB")
            console.print(hs_table)

    # 3. Recipe Comparison Matrix
    rec_table = Table(title=t("fit_matrix_title", lang), expand=True)
    rec_table.add_column(t("col_recipe", lang), style="bold")
    rec_table.add_column(t("col_max_bs", lang), justify="right", no_wrap=True)
    rec_table.add_column(t("col_peak_res", lang), justify="right", no_wrap=True)
    rec_table.add_column(t("col_step_ms", lang), justify="right", no_wrap=True)
    rec_table.add_column(t("col_tps", lang), justify="right", no_wrap=True)
    rec_table.add_column(t("col_recipe_note", lang), style="dim", overflow="fold")

    for r in report.recipes:
        is_best = r.recipe == report.recommended_recipe
        bs_str = f"[bold green]{r.max_safe_batch}[/]" if r.max_safe_batch > 0 else "[bold red]OOM (0)[/]"
        res_str = f"{r.peak_reserved_mb:.0f} MiB" if r.max_safe_batch > 0 else "-"
        time_str = f"{r.step_time_ms:.1f} ms" if r.max_safe_batch > 0 else "-"
        tps_str = (
            f"[bold green]{r.samples_per_sec:.1f} /s[/]"
            if is_best and r.max_safe_batch > 0
            else (f"{r.samples_per_sec:.1f} /s" if r.max_safe_batch > 0 else "-")
        )
        label = f"* {r.label}" if is_best else r.label
        note = _localized_bound_note(r.bound_reason, r.note, lang)
        rec_table.add_row(label, bs_str, res_str, time_str, tps_str, note)

    console.print(rec_table)

    # 4. Crisp Prescriptions
    rx_list = report.prescriptions if verbose else report.prescriptions[:3]
    if rx_list:
        lines: list[str] = []
        for idx, p in enumerate(rx_list, start=1):
            title, impact, detail = _format_prescription(p, lang)
            lines.append(f"[bold yellow][{p.priority}] {idx}. {title}[/]")
            lines.append(f"  {t('rx_impact', lang)}[green]{impact}[/]")
            lines.append(f"  {t('rx_why', lang)}{detail}")
            if p.snippet:
                indented = "\n".join(f"    {line}" for line in p.snippet.splitlines())
                lines.append(f"[dim]{indented}[/]")
            lines.append("")
        console.print(Panel("\n".join(lines).rstrip(), title=t("fit_rx_title", lang), border_style="green"))


def render_can_i_run(report: "CanIRunReport", console: Console, lang: str = "zh") -> None:
    """Render zero-download model VRAM feasibility report."""
    header = t(
        "cir_header",
        lang,
        model=report.model.name,
        params=report.model.params_b,
        source=report.model.source,
        gpu=report.gpu_name,
        total_gb=report.gpu_total_gb,
        free_gb=report.gpu_free_gb,
        seq=report.seq_len,
        bs=report.batch_size,
    )
    if report.max_q4_context is not None:
        header += f"\n[bold cyan]{t('cir_max_ctx', lang, ctx=report.max_q4_context)}[/]"
    console.print(Panel(header, title=t("cir_title", lang), border_style="cyan"))

    pad = (0, 0) if console.width <= 92 else (0, 1)
    table = Table(title=t("cir_table_title", lang), expand=True, padding=pad)
    table.add_column(t("cir_col_mode", lang), style="bold", min_width=10, ratio=2, overflow="fold")
    table.add_column(t("cir_col_quant", lang), no_wrap=True)
    table.add_column(t("cir_col_weights", lang), justify="right", no_wrap=True)
    table.add_column(t("cir_col_state", lang), justify="right", no_wrap=True)
    table.add_column(t("cir_col_total", lang), justify="right", no_wrap=True)
    table.add_column(t("cir_col_status", lang), justify="center", no_wrap=True)
    table.add_column(t("cir_col_note", lang), style="dim", min_width=16, ratio=2, overflow="fold")

    for s in report.scenarios:
        if s.status == "OK":
            st_str = f"[bold green]{t('cir_status_ok', lang)}[/]"
            note_col = f"+{s.margin_gb:.1f} GB"
        elif s.status == "TIGHT":
            st_str = f"[bold yellow]{t('cir_status_tight', lang)}[/]"
            note_col = f"+{s.margin_gb:.1f} GB"
        else:
            st_str = f"[bold red]{t('cir_status_oom', lang)}[/]"
            note_col = f"{s.margin_gb:.1f} GB"

        if s.max_context is not None:
            note_col += f" ({t('cir_max_ctx_note', lang, ctx=s.max_context)})"

        mode_key = f"cir_mode_{s.mode}"
        mode_lbl = t(mode_key, lang) if mode_key != s.mode else s.mode_label
        if mode_lbl == mode_key:
            mode_lbl = s.mode_label

        table.add_row(
            mode_lbl,
            s.quant,
            f"{s.weights_gb:.1f} GB",
            f"{s.kv_or_opt_gb:.1f} GB",
            f"[bold]{s.total_gb:.1f} GB[/]",
            st_str,
            note_col,
        )

    console.print(table)
    if report.recommended_cmd:
        console.print(
            Panel(
                f"[bold green]{t('cir_suggestion', lang, cmd=report.recommended_cmd)}[/]",
                border_style="green",
            )
        )


def render_clean(report: "CleanReport", console: Console, lang: str = "zh") -> None:
    """Render graceful VRAM cleanup summary."""
    summary = t(
        "clean_summary",
        lang,
        before=report.before_free_mb,
        after=report.after_free_mb,
        freed=report.net_freed_mb,
    )
    if report.dry_run:
        summary += f"\n[yellow]{t('clean_dry', lang)}[/]"
    console.print(Panel(summary, title=t("clean_title", lang), border_style="cyan"))

    if not report.actions:
        console.print(f"[dim]{t('clean_none', lang)}[/]")
        return

    table = Table(expand=True)
    table.add_column(t("clean_col_action", lang), style="bold", no_wrap=True)
    table.add_column(t("clean_col_target", lang), no_wrap=True)
    table.add_column(t("clean_col_status", lang), justify="center", no_wrap=True)
    table.add_column(t("clean_col_detail", lang), style="dim", overflow="fold")

    for a in report.actions:
        col = "green" if a.status == "applied" else ("yellow" if a.status == "dry_run" else "red")
        act_lbl = t(f"clean_act_{a.action}", lang)
        if act_lbl.startswith("clean_act_"):
            act_lbl = a.action
        st_lbl = t(f"clean_st_{a.status}", lang)
        if st_lbl.startswith("clean_st_"):
            st_lbl = a.status
        detail_lbl = a.detail
        if a.action == "wallpaper_pause" and a.status == "dry_run":
            detail_lbl = t("clean_detail_wallpaper_dry", lang)
        elif a.action == "wallpaper_pause" and a.status == "applied":
            detail_lbl = t("clean_detail_wallpaper_ok", lang)
        table.add_row(act_lbl, a.target, f"[{col}]{st_lbl}[/]", detail_lbl)
    console.print(table)


def render_run_report(report: "RunReport", console: Console, lang: str = "zh") -> None:
    """Render `gpudoc run` execution telemetry & OOM Post-Mortem Coroner panel."""
    temp_s = f"{report.max_temp_c:.0f}C" if report.max_temp_c is not None else "N/A"
    cmd_str = " ".join(report.command)
    summary = t(
        "run_summary",
        lang,
        cmd=cmd_str,
        code=report.exit_code,
        dur=report.duration_s,
        peak=report.peak_vram_mb,
        util=report.avg_gpu_util,
        temp=temp_s,
        spill=report.max_shared_spill_mb,
    )
    border = "red" if (report.oom_report or report.exit_code != 0) else "green"
    console.print(Panel(summary, title=t("run_title", lang), border_style=border))

    if report.oom_report and report.oom_report.get("oom_detected"):
        oom = report.oom_report
        cause_code = oom.get("root_cause", "GENERAL_OOM")
        cause_txt = t(f"oom_cause_{cause_code}", lang)
        fix_txt = t(f"oom_fix_{cause_code}", lang)

        lines = [
            f"[bold red]{cause_txt}[/]",
            f"[dim]{oom.get('exception', '')}[/]\n",
            f"[bold]{t('oom_culprit_hdr', lang)}[/]",
        ]
        for idx, c in enumerate(oom.get("culprits", []), start=1):
            loc = f"{c.get('filename')}:{c.get('line')} in {c.get('function')}()"
            lines.append(
                f"  [yellow]{idx}.[/] [bold]{loc}[/]  "
                f"([cyan]{c.get('total_mb', 0):.1f} MiB[/], {c.get('block_count', 0)} blocks)"
            )
            ctx_lines = c.get("context_lines") or []
            if idx == 1 and ctx_lines:
                for ctx in ctx_lines:
                    ln_num = ctx.get("line", 0)
                    txt = ctx.get("text", "")
                    if ctx.get("is_target"):
                        lines.append(f"      [bold red]> {ln_num:4d} | {txt}[/]")
                    else:
                        lines.append(f"      [dim]  {ln_num:4d} | {txt}[/]")
            elif c.get("code"):
                lines.append(f"      [dim]> {c['code']}[/]")

        lines.append(f"\n[bold green]{t('watch_fix_label', lang)}[/]{fix_txt}")
        culprits = oom.get("culprits") or []
        if culprits:
            top_fn = str(culprits[0].get("filename") or "")
            if top_fn.lower().endswith(".py"):
                lines.append(f"[bold cyan]{t('oom_autofix_hint', lang, path=top_fn)}[/]")
        console.print(Panel("\n".join(lines), title=t("oom_title", lang), border_style="red"))


def render_fix_report(report: "FixReport", console: Console, lang: str = "zh") -> None:
    """Render `gpudoc fix` AST surgical report, unified diff, and live verification."""
    if report.output_path:
        mode = t("fix_mode_output", lang, output=report.output_path)
    elif report.applied:
        mode = t("fix_mode_applied", lang, backup=report.backup_path or "-")
    else:
        mode = t("fix_mode_dry", lang)

    summary = t("fix_summary", lang, path=report.target_path, count=len(report.fixes), mode=mode)
    border = "green" if (report.applied or report.output_path or not report.fixes) else "yellow"
    console.print(Panel(summary, title=t("fix_title", lang), border_style=border))

    if not report.fixes:
        console.print(f"[green]{t('fix_no_issues', lang)}[/]")
        return

    table = Table(show_header=True, header_style="bold cyan", expand=True)
    table.add_column(t("fix_col_line", lang), justify="right", min_width=4, no_wrap=True)
    table.add_column(t("fix_col_rule", lang), ratio=2, overflow="fold")
    table.add_column(t("fix_col_before", lang), ratio=2, overflow="fold")
    table.add_column(t("fix_col_after", lang), ratio=3, overflow="fold")
    for fx in report.fixes:
        table.add_row(str(fx.line_no), f"[yellow]{fx.rule_id}[/]", f"[red]{fx.before}[/]", f"[green]{fx.after}[/]")
    console.print(table)

    if report.diff_text:
        diff_lines = []
        for ln in report.diff_text.splitlines():
            if ln.startswith("+") and not ln.startswith("+++"):
                diff_lines.append(f"[green]{ln}[/]")
            elif ln.startswith("-") and not ln.startswith("---"):
                diff_lines.append(f"[red]{ln}[/]")
            else:
                diff_lines.append(f"[dim]{ln}[/]")
        console.print(Panel("\n".join(diff_lines), title=t("fix_diff_hdr", lang), border_style="blue"))

    if report.verification:
        v = report.verification
        b_st = t("fix_verify_oom", lang) if v.before_oom else t("fix_verify_ok", lang)
        a_st = t("fix_verify_oom", lang) if v.after_oom else t("fix_verify_ok", lang)
        lines = [
            t("fix_verify_before", lang, code=v.before_exit_code, status=b_st, peak=v.before_peak_mb, dur=v.before_duration_s),
            t("fix_verify_after", lang, code=v.after_exit_code, status=a_st, peak=v.after_peak_mb, dur=v.after_duration_s),
            f"[bold green]{t('fix_verify_pass', lang)}[/]" if v.improved else f"[dim]{t('fix_verify_unchanged', lang)}[/]",
        ]
        console.print(Panel("\n".join(lines), title=t("fix_verify_hdr", lang), border_style="green" if v.improved else "yellow"))
    elif not report.applied and not report.output_path:
        console.print(f"[dim]{t('fix_hint_apply', lang)}[/]")


def render_trace_report(report: "TraceReport", console: Console, lang: str = "zh") -> None:
    """Render `gpudoc trace` summary + HTML microscope link."""
    summary = t(
        "trace_summary",
        lang,
        cmd=" ".join(report.command),
        code=report.exit_code,
        samples=len(report.points),
        peak=report.peak_vram_mb,
    )
    console.print(Panel(summary, title=t("trace_title", lang), border_style="cyan" if report.exit_code == 0 else "red"))
    if report.html_path:
        console.print(f"[bold green]{t('trace_saved', lang, path=report.html_path)}[/]")


def render_shield_report(report: "ShieldReport", console: Console, lang: str = "zh") -> None:
    """Render `gpudoc shield` overnight airbag summary & interventions."""
    summary = t(
        "shield_summary",
        lang,
        cmd=" ".join(report.command),
        code=report.exit_code,
        dur=report.duration_s,
        peak=report.peak_vram_mb,
        interventions=report.interventions,
    )
    console.print(Panel(summary, title=t("shield_title", lang), border_style="green" if report.exit_code == 0 else "red"))
    if report.events:
        lines = [f"[dim]{e.t_s:6.1f}s[/]  [yellow][{e.kind}][/]  {e.message}" for e in report.events]
        console.print(Panel("\n".join(lines), title=t("shield_events_hdr", lang), border_style="yellow"))
    else:
        console.print(f"[dim]{t('shield_no_events', lang)}[/]")
    if report.dump_path:
        console.print(f"[yellow]{t('shield_dump_saved', lang, path=report.dump_path)}[/]")
    if report.webhook_status:
        console.print(f"[cyan]{t('shield_webhook_sent', lang, status=report.webhook_status)}[/]")


def render_launch_plan(report: "LaunchPlanReport", console: Console, lang: str = "zh") -> None:
    """Render `gpudoc launch` multi-engine optimal command matrix."""
    summary = t(
        "launch_summary",
        lang,
        model=report.model_name,
        params=report.params_b,
        engine=report.selected_engine,
        usable=report.usable_vram_gb,
        total=report.total_vram_gb,
    )
    console.print(Panel(summary, title=t("launch_title", lang), border_style="cyan"))

    table = Table(show_header=True, header_style="bold cyan", expand=True)
    table.add_column(t("launch_col_engine", lang), no_wrap=True)
    table.add_column(t("launch_col_quant", lang), no_wrap=True)
    table.add_column(t("launch_col_ctx", lang), justify="right", no_wrap=True)
    table.add_column(t("launch_col_offload", lang), no_wrap=True)
    table.add_column(t("launch_col_notes", lang), ratio=1, overflow="fold")

    cmd_lines: list[tuple[str, str]] = []
    for p in report.plans:
        mark = "* " if p.engine == report.selected_engine else "  "
        style = "bold green" if p.engine == report.selected_engine else ""
        offload_s = f"{p.offload_pct:.0f}% ({p.gpu_layers})"
        if p.env_vars:
            if sys.platform == "win32":
                env_prefix = "; ".join(f'$env:{k}="{v}"' for k, v in p.env_vars.items()) + ";"
            else:
                env_prefix = " ".join(f"{k}={v}" for k, v in p.env_vars.items())
            full_cmd = f"{env_prefix} {p.command_str}".strip()
        else:
            full_cmd = p.command_str
        cmd_lines.append((p.engine, full_cmd))
        table.add_row(
            f"[{style}]{mark}{p.engine}[/]" if style else f"{mark}{p.engine}",
            p.quant,
            f"{p.context_len:,}",
            offload_s,
            p.notes,
        )
    console.print(table)
    console.print(f"\n[bold cyan]{t('launch_copy_hdr', lang)}[/]")
    for eng, full_cmd in cmd_lines:
        if eng == report.selected_engine:
            console.print(f"[bold green]* {eng}:[/]")
            console.print(full_cmd, markup=False, soft_wrap=True)
        else:
            console.print(f"[dim]  {eng}:[/]")
            console.print(full_cmd, style="dim", markup=False, soft_wrap=True)


def render_fix_directory_report(report: "DirFixReport", console: Console, lang: str = "zh") -> None:
    """Render recursive directory-wide `gpudoc fix <dir>` scan/patch summary."""
    mode = (
        t("fix_mode_applied", lang, backup="*.bak")
        if report.applied
        else t("fix_mode_dry", lang)
    )
    summary = t(
        "fix_dir_summary",
        lang,
        root=report.root_path,
        files=report.scanned_files,
        affected=report.files_with_issues,
        fixes=report.total_fixes,
        mode=mode,
    )
    border = "green" if (report.applied or report.total_fixes == 0) else "yellow"
    console.print(Panel(summary, title=t("fix_dir_title", lang), border_style=border))

    if report.reports:
        table = Table(show_header=True, header_style="bold cyan", expand=True)
        table.add_column(t("fix_dir_col_file", lang), ratio=3, overflow="fold")
        table.add_column(t("fix_dir_col_count", lang), justify="right", no_wrap=True)
        table.add_column(t("fix_dir_col_rules", lang), ratio=3, overflow="fold")
        for rep in report.reports:
            rules = ", ".join(sorted({f.rule_id for f in rep.fixes}))
            table.add_row(rep.target_path, str(len(rep.fixes)), f"[yellow]{rules}[/]")
        console.print(table)
    else:
        console.print(f"[green]{t('fix_dir_clean', lang, files=report.scanned_files)}[/]")

    if report.skipped_syntax_errors:
        lines = [f"[bold yellow]{t('fix_dir_syntax_skip', lang, count=len(report.skipped_syntax_errors))}[/]"]
        for rel, msg in report.skipped_syntax_errors[:10]:
            lines.append(f"  [dim]{rel}: {msg}[/]")
        console.print(Panel("\n".join(lines), border_style="yellow"))
