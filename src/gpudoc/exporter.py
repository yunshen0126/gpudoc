"""Zero-dependency dark-theme geek SVG report card exporter."""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from gpudoc.benchmark import HardwareBenchmark
    from gpudoc.estimator import CanIRunReport
    from gpudoc.profiler import DiagnosisReport

_BG = "#0d1117"
_CARD = "#161b22"
_BORDER = "#30363d"
_TEXT = "#e6edf3"
_MUTED = "#8b949e"
_CYAN = "#58a6ff"
_GREEN = "#3fb950"
_YELLOW = "#d29922"
_RED = "#f85149"
_PURPLE = "#bc8cff"
_FONT = "'Segoe UI', 'Microsoft YaHei', system-ui, -apple-system, sans-serif"


def _svg_shell(width: int, height: int, body: str) -> str:
    from gpudoc import __version__

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">\n'
        f'<rect width="{width}" height="{height}" rx="14" fill="{_BG}"/>\n'
        f'<rect x="1" y="1" width="{width - 2}" height="{height - 2}" rx="13" '
        f'fill="none" stroke="{_BORDER}" stroke-width="1.5"/>\n'
        f"{body}\n"
        f'<text x="{width - 24}" y="{height - 14}" text-anchor="end" '
        f'font-family="{_FONT}" font-size="11" fill="{_MUTED}">powered by gpudoc v{escape(__version__)}</text>\n'
        "</svg>\n"
    )


def export_fit_svg(report: "DiagnosisReport", path: str | Path) -> Path:
    """Export a dark-theme PyTorch VRAM & speedup report card as SVG."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    width = 860
    recipes = report.recipes or []
    height = 290 + max(len(recipes), 1) * 48

    best = next((r for r in recipes if r.recipe == report.recommended_recipe and r.max_safe_batch > 0), None)
    fp32 = next((r for r in recipes if r.recipe == "fp32" and r.max_safe_batch > 0), None)
    headline = "N/A"
    if best and fp32 and best.recipe != "fp32" and fp32.samples_per_sec > 0:
        headline = f"{best.samples_per_sec / fp32.samples_per_sec:.2f}x FASTER"
    elif best:
        headline = f"MAX BATCH {best.max_safe_batch}"

    parts: list[str] = [
        f'<text x="28" y="40" font-family="{_FONT}" font-size="20" font-weight="700" fill="{_TEXT}">'
        f'gpudoc fit — {escape(report.model_name)}</text>',
        f'<text x="28" y="64" font-family="{_FONT}" font-size="13" fill="{_MUTED}">'
        f'{escape(report.scan.device.name)}  |  {report.param_count / 1e6:.2f}M params  |  '
        f'Safe Budget: {report.budget_mb:.0f} MiB</text>',
        f'<rect x="{width - 210}" y="22" width="182" height="44" rx="8" fill="#132e21" stroke="{_GREEN}" stroke-width="1.5"/>',
        f'<text x="{width - 119}" y="49" text-anchor="middle" font-family="{_FONT}" font-size="16" font-weight="700" fill="{_GREEN}">'
        f'{escape(headline)}</text>',
    ]

    # Anatomy stacked bar
    if report.anatomy:
        a = report.anatomy
        parts.append(
            f'<text x="28" y="102" font-family="{_FONT}" font-size="13" font-weight="600" fill="{_TEXT}">'
            f'FP32 / Reference VRAM Breakdown (batch={a.batch_size}, peak={a.peak_reserved_mb:.0f} MiB)</text>'
        )
        bar_x, bar_y, bar_w, bar_h = 28, 114, width - 56, 22
        parts.append(f'<rect x="{bar_x}" y="{bar_y}" width="{bar_w}" height="{bar_h}" rx="6" fill="{_CARD}"/>')
        segs = [
            ("Params", a.params_mb, _CYAN),
            ("Grads", a.gradients_mb, _PURPLE),
            ("Opt", a.optimizer_mb, _YELLOW),
            ("Activations", a.activations_mb, _RED),
            ("Cache", a.fragmentation_mb, _MUTED),
        ]
        total = max(sum(v for _, v, _ in segs), 1.0)
        cur_x = float(bar_x)
        legend_x = 28
        for idx, (lbl, val, col) in enumerate(segs):
            seg_w = (val / total) * bar_w
            if seg_w > 1.5:
                parts.append(f'<rect x="{cur_x:.1f}" y="{bar_y}" width="{seg_w:.1f}" height="{bar_h}" rx="3" fill="{col}"/>')
                cur_x += seg_w
            parts.append(f'<circle cx="{legend_x + 5}" cy="{bar_y + 38}" r="5" fill="{col}"/>')
            parts.append(
                f'<text x="{legend_x + 15}" y="{bar_y + 42}" font-family="{_FONT}" font-size="11.5" fill="{_MUTED}">'
                f'{lbl}: {val:.0f} MiB</text>'
            )
            legend_x += 155

    # Recipe horizontal bars
    y_start = 195
    parts.append(
        f'<text x="28" y="{y_start}" font-family="{_FONT}" font-size="13" font-weight="600" fill="{_TEXT}">'
        f'Safe Batch &amp; Throughput Comparison</text>'
    )
    max_tps = max((r.samples_per_sec for r in recipes), default=1.0) or 1.0
    for i, r in enumerate(recipes):
        ry = y_start + 18 + i * 46
        is_best = r.recipe == report.recommended_recipe
        parts.append(
            f'<rect x="28" y="{ry}" width="{width - 56}" height="38" rx="7" '
            f'fill="{_CARD}" stroke="{_GREEN if is_best else _BORDER}" stroke-width="{"1.5" if is_best else "1"}"/>'
        )
        parts.append(
            f'<text x="42" y="{ry + 24}" font-family="{_FONT}" font-size="13" font-weight="600" '
            f'fill="{_GREEN if is_best else _TEXT}">{escape(r.label)}</text>'
        )
        bar_left = 270
        bar_max_w = 290
        bw = (r.samples_per_sec / max_tps) * bar_max_w if r.max_safe_batch > 0 else 0
        parts.append(f'<rect x="{bar_left}" y="{ry + 12}" width="{bar_max_w}" height="14" rx="4" fill="#21262d"/>')
        if bw > 0:
            parts.append(
                f'<rect x="{bar_left}" y="{ry + 12}" width="{bw:.1f}" height="14" rx="4" '
                f'fill="{_GREEN if is_best else _CYAN}"/>'
            )
        stat_str = (
            f"batch={r.max_safe_batch}  |  {r.samples_per_sec:.1f} /s  |  {r.peak_reserved_mb:.0f} MiB"
            if r.max_safe_batch > 0
            else "OOM (batch=1)"
        )
        parts.append(
            f'<text x="{width - 42}" y="{ry + 24}" text-anchor="end" font-family="{_FONT}" '
            f'font-size="12.5" fill="{_TEXT if r.max_safe_batch > 0 else _RED}">{escape(stat_str)}</text>'
        )

    out_path.write_text(_svg_shell(width, height, "\n".join(parts)), encoding="utf-8")
    return out_path


def export_bench_svg(bench: "HardwareBenchmark", path: str | Path) -> Path:
    """Export an empirical Roofline hardware benchmark SVG card."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    width = 820
    height = 220 + max(len(bench.precisions), 1) * 48
    max_tf = max((p.tflops for p in bench.precisions), default=1.0) or 1.0

    parts: list[str] = [
        f'<text x="28" y="40" font-family="{_FONT}" font-size="20" font-weight="700" fill="{_TEXT}">'
        f'gpudoc bench — {escape(bench.device_name)}</text>',
        f'<text x="28" y="64" font-family="{_FONT}" font-size="13" fill="{_MUTED}">'
        f'SM {escape(bench.compute_capability)}  |  VRAM BW: {bench.vram_bw_gbs:.1f} GB/s  |  '
        f'PCIe H2D: {bench.pcie_pageable_gbs:.1f} -&gt; {bench.pcie_pinned_gbs:.1f} GB/s (Pinned)</text>',
    ]

    for i, p in enumerate(bench.precisions):
        ry = 98 + i * 48
        bw = (p.tflops / max_tf) * 380
        parts.append(f'<rect x="28" y="{ry}" width="{width - 56}" height="38" rx="7" fill="{_CARD}" stroke="{_BORDER}"/>')
        parts.append(f'<text x="44" y="{ry + 24}" font-family="{_FONT}" font-size="13.5" font-weight="700" fill="{_CYAN}">{escape(p.precision.upper())}</text>')
        parts.append(f'<rect x="150" y="{ry + 12}" width="380" height="14" rx="4" fill="#21262d"/>')
        parts.append(f'<rect x="150" y="{ry + 12}" width="{bw:.1f}" height="14" rx="4" fill="{_GREEN}"/>')
        parts.append(
            f'<text x="{width - 42}" y="{ry + 24}" text-anchor="end" font-family="{_FONT}" font-size="12.5" fill="{_TEXT}">'
            f'{p.tflops:.2f} TFLOPS  |  Ridge {p.ridge_point_flops_per_byte:.1f} FLOPs/B</text>'
        )

    out_path.write_text(_svg_shell(width, height, "\n".join(parts)), encoding="utf-8")
    return out_path


def export_can_i_run_svg(report: "CanIRunReport", path: str | Path) -> Path:
    """Export a zero-download model feasibility report card as SVG."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    width = 860
    height = 200 + max(len(report.scenarios), 1) * 46
    parts: list[str] = [
        f'<text x="28" y="40" font-family="{_FONT}" font-size="20" font-weight="700" fill="{_TEXT}">'
        f'gpudoc can-i-run — {escape(report.model.name)} ({report.model.params_b:.2f}B)</text>',
        f'<text x="28" y="64" font-family="{_FONT}" font-size="13" fill="{_MUTED}">'
        f'{escape(report.gpu_name)} (Total {report.gpu_total_gb:.1f} GB | Free {report.gpu_free_gb:.1f} GB)  |  '
        f'Seq {report.seq_len}  |  Batch {report.batch_size}</text>',
    ]
    if report.max_q4_context is not None:
        parts.append(
            f'<rect x="{width - 236}" y="22" width="208" height="42" rx="8" fill="#132e21" stroke="{_CYAN}" stroke-width="1.5"/>'
        )
        parts.append(
            f'<text x="{width - 132}" y="48" text-anchor="middle" font-family="{_FONT}" font-size="13" font-weight="700" fill="{_CYAN}">'
            f'Q4 Max Ctx: {report.max_q4_context:,}</text>'
        )

    for i, s in enumerate(report.scenarios):
        ry = 96 + i * 46
        col = _GREEN if s.status == "OK" else (_YELLOW if s.status == "TIGHT" else _RED)
        parts.append(f'<rect x="28" y="{ry}" width="{width - 56}" height="38" rx="7" fill="{_CARD}" stroke="{_BORDER}"/>')
        parts.append(f'<text x="44" y="{ry + 24}" font-family="{_FONT}" font-size="13" font-weight="600" fill="{_TEXT}">{escape(s.mode_label)}</text>')
        parts.append(f'<text x="310" y="{ry + 24}" font-family="{_FONT}" font-size="12.5" fill="{_MUTED}">{s.total_gb:.1f} GB ({s.quant})</text>')
        parts.append(f'<rect x="520" y="{ry + 8}" width="72" height="22" rx="5" fill="{col}" fill-opacity="0.18" stroke="{col}"/>')
        parts.append(f'<text x="556" y="{ry + 23}" text-anchor="middle" font-family="{_FONT}" font-size="12" font-weight="700" fill="{col}">{s.status}</text>')
        margin_txt = f"+{s.margin_gb:.1f} GB free" if s.margin_gb >= 0 else f"{s.margin_gb:.1f} GB short"
        parts.append(f'<text x="{width - 42}" y="{ry + 24}" text-anchor="end" font-family="{_FONT}" font-size="12" fill="{col}">{escape(margin_txt)}</text>')

    out_path.write_text(_svg_shell(width, height, "\n".join(parts)), encoding="utf-8")
    return out_path
