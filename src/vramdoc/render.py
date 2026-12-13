"""Rich terminal dashboards for vramdoc scan, bench, and fit reports."""

from __future__ import annotations

from typing import TYPE_CHECKING

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from vramdoc.scanner import ScanReport
from vramdoc.watcher import WatchReport

if TYPE_CHECKING:
    from vramdoc.benchmark import HardwareBenchmark
    from vramdoc.profiler import DiagnosisReport

_CATEGORY_STYLE = {
    "reclaimable_high": ("ASSASSIN", "bold red"),
    "reclaimable_app": ("APP", "yellow"),
    "ai_compute": ("AI", "bold cyan"),
    "system_essential": ("SYSTEM", "dim"),
    "other": ("OTHER", "white"),
}

_SEVERITY_STYLE = {
    "CRITICAL": "bold red",
    "WARN": "bold yellow",
    "INFO": "cyan",
    "OK": "bold green",
}


def make_console() -> Console:
    return Console(highlight=False, soft_wrap=True)


def render_scan(report: ScanReport, console: Console, top: int = 15, show_cmd: bool = False) -> None:
    d = report.device
    used_pct = (d.used_mb / max(d.total_mb, 1.0)) * 100.0
    util_str = f"{d.utilization_pct:.0f}%" if d.utilization_pct is not None else "N/A"
    temp_str = f"{d.temperature_c:.0f}C" if d.temperature_c is not None else "N/A"
    pwr_str = (
        f"{d.power_draw_w:.0f}W / {d.power_limit_w:.0f}W"
        if d.power_draw_w is not None and d.power_limit_w is not None
        else "N/A"
    )

    header = (
        f"[bold cyan]GPU {d.index}: {d.name}[/] ({d.driver_model}, driver {d.driver_version})\n"
        f"VRAM: [bold]{d.used_mb:.0f} / {d.total_mb:.0f} MiB[/] ({used_pct:.1f}% used)  |  "
        f"Free: [bold green]{d.free_mb:.0f} MiB[/]  |  "
        f"Util: {util_str}  |  Temp: {temp_str}  |  Power: {pwr_str}"
    )
    console.print(Panel(header, title="vramdoc scan — GPU Status", border_style="cyan"))

    table = Table(title=f"Per-Process VRAM Attribution (Top {top})", show_lines=False)
    table.add_column("PID", justify="right", style="dim", width=7)
    if show_cmd:
        table.add_column("User", style="dim", max_width=14)
    table.add_column("Process", style="bold", min_width=16)
    table.add_column("Dedicated", justify="right", width=11)
    table.add_column("Shared", justify="right", width=10)
    table.add_column("Tag", justify="center", width=10)
    table.add_column("Action / Note", style="dim")

    for proc in report.processes[:top]:
        if proc.suspected_zombie:
            tag_text, tag_style = ("ZOMBIE?", "bold magenta")
        else:
            tag_text, tag_style = _CATEGORY_STYLE.get(proc.category, ("OTHER", "white"))
        ded_style = "bold red" if proc.category == "reclaimable_high" else "white"
        note = proc.cmdline if (show_cmd and proc.cmdline and not proc.suspected_zombie) else proc.hint
        row = [str(proc.pid)]
        if show_cmd:
            row.append(proc.username or "-")
        row.extend(
            [
                proc.name,
                f"[{ded_style}]{proc.dedicated_mb:.1f} MiB[/]",
                f"{proc.shared_mb:.1f} MiB",
                f"[{tag_style}]{tag_text}[/]",
                note,
            ]
        )
        table.add_row(*row)

    if not report.processes:
        empty = ["-", "(no active GPU memory consumers > 1 MiB)", "-", "-", "-", "-"]
        if show_cmd:
            empty.insert(1, "-")
        table.add_row(*empty)

    console.print(table)

    summary = (
        f"Reclaimable now: [bold yellow]~{report.reclaimable_mb:.0f} MiB[/] "
        f"(High-priority: [bold red]{report.reclaimable_high_mb:.0f} MiB[/])  |  "
        f"Total Shared GPU Mem: {report.total_shared_mb:.0f} MiB"
    )
    tips_text = "\n".join(f" - {t}" for t in report.tips)
    console.print(
        Panel(f"{summary}\n\n[bold]Recommendations:[/]\n{tips_text}", title="Pre-Train Action Plan", border_style="yellow")
    )


def render_scan_all(reports: list[ScanReport], console: Console, top: int = 10, show_cmd: bool = False) -> None:
    """Render a multi-GPU server overview and recommend the cleanest GPU."""
    if not reports:
        console.print("[red]No GPUs detected.[/]")
        return

    overview = Table(title="vramdoc scan --all — Multi-GPU Server Overview")
    overview.add_column("GPU", justify="right", style="bold cyan", width=5)
    overview.add_column("Name", style="bold")
    overview.add_column("Free VRAM", justify="right")
    overview.add_column("Used / Total", justify="right")
    overview.add_column("Util", justify="right")
    overview.add_column("Temp", justify="right")
    overview.add_column("Procs (Zombie?)", justify="right")

    best_report = max(reports, key=lambda r: (r.device.free_mb, -(r.device.utilization_pct or 0.0)))
    for rep in reports:
        d = rep.device
        zombies = sum(1 for p in rep.processes if p.suspected_zombie)
        z_str = f"{len(rep.processes)} ([bold magenta]{zombies} zombie?[/])" if zombies else str(len(rep.processes))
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
        f"[bold green]Recommended GPU:[/] CUDA:{best_report.device.index} "
        f"({best_report.device.name}, {best_report.device.free_mb:.0f} MiB free)\n"
    )
    for rep in reports:
        render_scan(rep, console, top=top, show_cmd=show_cmd)


def render_benchmark(bench: HardwareBenchmark, console: Console) -> None:
    mode = "quick" if bench.quick else "standard"
    info = (
        f"[bold cyan]{bench.device_name}[/] (SM {bench.compute_capability}, mode: {mode})\n"
        f"VRAM Copy Bandwidth: [bold green]{bench.vram_bw_gbs:.1f} GB/s[/]  |  "
        f"PCIe H2D Pageable: [yellow]{bench.pcie_pageable_gbs:.2f} GB/s[/]  |  "
        f"PCIe H2D Pinned: [bold green]{bench.pcie_pinned_gbs:.2f} GB/s[/]"
    )
    console.print(Panel(info, title="vramdoc bench — Empirical Hardware Ceilings", border_style="cyan"))

    table = Table(title="Measured Compute & Roofline Ridge Points")
    table.add_column("Precision", style="bold")
    table.add_column("GEMM Throughput", justify="right")
    table.add_column("Roofline Ridge Point", justify="right")
    table.add_column("Interpretation", style="dim")

    for p in bench.precisions:
        interp = (
            "Compute-heavy ops easily reach peak"
            if p.ridge_point_flops_per_byte < 80
            else "Needs high arithmetic intensity (batch/tile) to saturate Tensor Cores"
        )
        table.add_row(
            p.precision.upper(),
            f"[bold green]{p.tflops:.2f} TFLOPS[/]",
            f"{p.ridge_point_flops_per_byte:.1f} FLOPs/Byte",
            interp,
        )

    console.print(table)


def render_diagnosis(report: DiagnosisReport, console: Console) -> None:
    d = report.scan.device
    param_m = report.param_count / 1e6
    header = (
        f"Model: [bold cyan]{report.model_name}[/] ({param_m:.2f}M params)  |  "
        f"GPU: [bold]{d.name}[/] ({d.total_mb:.0f} MiB)\n"
        f"Free VRAM now: [bold green]{d.free_mb:.0f} MiB[/]  |  "
        f"Safe Budget (with {report.headroom_mb:.0f} MiB headroom): [bold]{report.budget_mb:.0f} MiB[/]  |  "
        f"Background Reclaimable: [yellow]~{report.scan.reclaimable_mb:.0f} MiB[/]"
    )
    console.print(Panel(header, title="vramdoc fit — Training VRAM Diagnosis", border_style="cyan"))

    # 1. Memory Anatomy
    if report.anatomy is not None:
        a = report.anatomy
        anat_table = Table(title=f"VRAM Anatomy (batch={a.batch_size}, recipe={a.recipe})")
        anat_table.add_column("Component", style="bold")
        anat_table.add_column("Size (MiB)", justify="right")
        anat_table.add_column("Share of Reserved", justify="right")

        denom = max(a.peak_reserved_mb, 1.0)
        rows = [
            ("Model Parameters + Buffers", a.params_mb),
            ("Gradients", a.gradients_mb),
            ("Optimizer States", a.optimizer_mb),
            ("Forward Activations (est.)", a.activations_mb),
            ("Allocator Cache / Fragmentation", a.fragmentation_mb),
        ]
        for label, val in rows:
            anat_table.add_row(label, f"{val:.1f} MiB", f"{(val / denom) * 100:.1f}%")
        anat_table.add_row(
            "[bold]Peak Reserved Total[/]",
            f"[bold]{a.peak_reserved_mb:.1f} MiB[/]",
            f"[bold]100.0%[/] (allocated {a.peak_allocated_mb:.1f} MiB)",
        )
        console.print(anat_table)

        if a.hotspots:
            hs_table = Table(title="Top-5 Activation Memory Hotspots (Single Forward)")
            hs_table.add_column("Layer", style="bold")
            hs_table.add_column("Type", style="dim")
            hs_table.add_column("Output Shape")
            hs_table.add_column("Output Size", justify="right")
            for h in a.hotspots:
                hs_table.add_row(h.name, h.module_type, h.output_shape, f"{h.activation_mb:.2f} MiB")
            console.print(hs_table)

    # 2. Recipe comparison matrix
    rec_table = Table(title="Auto-Tuned Safe Batch Size & Throughput Matrix")
    rec_table.add_column("Recipe", style="bold")
    rec_table.add_column("Max Safe Batch", justify="right")
    rec_table.add_column("Peak Reserved", justify="right")
    rec_table.add_column("Step Time", justify="right")
    rec_table.add_column("Throughput", justify="right")
    rec_table.add_column("Note", style="dim")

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
        rec_table.add_row(label, bs_str, res_str, time_str, tps_str, r.note)

    console.print(rec_table)

    # 3. Prescriptions
    if report.prescriptions:
        lines: list[str] = []
        for idx, p in enumerate(report.prescriptions, start=1):
            lines.append(f"[bold yellow][{p.priority}] {idx}. {p.title}[/]")
            lines.append(f"    Impact: [green]{p.impact}[/]")
            lines.append(f"    Why: {p.detail}")
            if p.snippet:
                indented = "\n".join(f"      {line}" for line in p.snippet.splitlines())
                lines.append(f"[dim]{indented}[/]")
            lines.append("")
        console.print(Panel("\n".join(lines).rstrip(), title="Prescriptions (Actionable Fixes)", border_style="green"))


def render_watch(report: WatchReport, console: Console) -> None:
    """Render live GPU & host slowdown diagnosis."""
    temp_str = f"{report.avg_temp_c:.1f}C (max {report.max_temp_c:.0f}C)" if report.avg_temp_c is not None else "N/A"
    clk_str = f"{report.avg_sm_clock_mhz:.0f} MHz" if report.avg_sm_clock_mhz is not None else "N/A"
    pid_str = f"PID {report.watched_pid}" if report.watched_pid is not None else "All processes"

    header = (
        f"[bold cyan]GPU {report.device_index}: {report.device_name}[/]  |  "
        f"Window: {report.duration_s:.1f}s ({report.sample_count} samples)  |  Scope: {pid_str}\n"
        f"GPU Util: [bold]{report.avg_gpu_util:.1f}%[/] avg (min {report.min_gpu_util:.0f}%, max {report.max_gpu_util:.0f}%, idle {report.low_util_ratio * 100:.0f}%)  |  "
        f"Mem Ctrl Util: {report.avg_mem_util:.1f}%\n"
        f"VRAM: {report.vram_start_mb:.0f} -> {report.vram_end_mb:.0f} MiB (delta {report.vram_delta_mb:+.1f} MiB)  |  "
        f"SM Clock: {clk_str}  |  Temp: {temp_str}  |  Host CPU: {report.avg_host_cpu_pct:.1f}%"
    )
    console.print(Panel(header, title="vramdoc watch — Live Bottleneck & Leak Telemetry", border_style="cyan"))

    if report.throttle_counts:
        t_table = Table(title="NVML Hardware/Power Throttle Events")
        t_table.add_column("Reason", style="bold yellow")
        t_table.add_column("Samples Triggered", justify="right")
        for reason, cnt in sorted(report.throttle_counts.items(), key=lambda kv: -kv[1]):
            t_table.add_row(reason, f"{cnt} / {report.sample_count}")
        console.print(t_table)

    if report.contenders:
        c_table = Table(title="Top Host CPU Contenders (Noisy Neighbors)")
        c_table.add_column("PID", justify="right", style="dim", width=7)
        c_table.add_column("Process", style="bold")
        c_table.add_column("User", style="dim")
        c_table.add_column("CPU % (Host)", justify="right")
        for c in report.contenders:
            c_table.add_row(str(c.pid), c.name, c.username or "-", f"{c.cpu_pct:.1f}%")
        console.print(c_table)

    f_lines: list[str] = []
    for f in report.findings:
        sev_style = _SEVERITY_STYLE.get(f.severity, "white")
        f_lines.append(f"[{sev_style}][{f.severity}] {f.title}[/] ({f.code})")
        f_lines.append(f"    {f.detail}")
        f_lines.append(f"    [green]Fix:[/] {f.fix}")
        f_lines.append("")
    console.print(Panel("\n".join(f_lines).rstrip(), title="Live Diagnosis Findings", border_style="yellow"))
