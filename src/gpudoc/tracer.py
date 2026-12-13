"""Interactive HTML VRAM & GPU Timeline Microscope (`gpudoc trace`)."""

from __future__ import annotations

import html
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

from gpudoc.booster import boost_context
from gpudoc.runner import normalize_command
from gpudoc.scanner import get_gpu_info, get_windows_process_vram
from gpudoc.watcher import _read_nvml_sample


@dataclass
class TracePoint:
    t_s: float
    vram_mb: float
    shared_spill_mb: float
    gpu_util: float
    mem_util: float
    temp_c: Optional[float]
    power_w: Optional[float]
    sm_clock_mhz: Optional[int]


@dataclass
class TraceReport:
    command: list[str]
    exit_code: int
    duration_s: float
    gpu_name: str
    vram_total_mb: float
    peak_vram_mb: float
    max_shared_spill_mb: float
    avg_gpu_util: float
    points: list[TracePoint] = field(default_factory=list)
    snapshot_summary: Optional[dict[str, Any]] = None
    oom_report: Optional[dict[str, Any]] = None
    html_path: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "command": self.command,
            "exit_code": self.exit_code,
            "duration_s": self.duration_s,
            "gpu_name": self.gpu_name,
            "vram_total_mb": self.vram_total_mb,
            "peak_vram_mb": self.peak_vram_mb,
            "max_shared_spill_mb": self.max_shared_spill_mb,
            "avg_gpu_util": self.avg_gpu_util,
            "points": [asdict(p) for p in self.points],
            "snapshot_summary": self.snapshot_summary,
            "oom_report": self.oom_report,
            "html_path": self.html_path,
        }


def render_trace_html(report: TraceReport, lang: str = "en") -> str:
    """Render a self-contained, zero-CDN OLED Hardware Microscope HTML page."""
    is_zh = lang == "zh"
    labels = {
        "title": "gpudoc trace — 显存时间线显微镜" if is_zh else "gpudoc trace — VRAM Timeline Microscope",
        "cmd": "执行命令" if is_zh else "Command",
        "exit": "退出码" if is_zh else "Exit Code",
        "dur": "总耗时" if is_zh else "Duration",
        "peak": "峰值显存" if is_zh else "Peak VRAM",
        "spill": "WDDM 共享溢出" if is_zh else "Shared Spill",
        "util": "平均 GPU 利用率" if is_zh else "Avg GPU Util",
        "chart_hdr": "显存占用与 GPU 利用率时间线（悬停示波查看逐点数据）" if is_zh else "VRAM & Compute Oscilloscope (Hover for Telemetry)",
        "hotspots_hdr": "Top-15 显存分配源码热点（点击或按回车展开上下文）" if is_zh else "Top-15 Source Allocation Hotspots (Click or Press Enter for Context)",
        "no_hotspots": "本次运行未捕获到 CUDA 张量分配快照（可能未使用 CUDA 或以纯 CPU 运行）。" if is_zh else "No CUDA allocation snapshot captured (non-CUDA or CPU-only run).",
        "export_btn": "导出 JSON 数据" if is_zh else "Export JSON",
        "oom_banner": "检测到 OOM 崩溃" if is_zh else "OOM Crash Detected",
        "fix_copy": "复制一键自动修复命令" if is_zh else "Copy Auto-Fix Command",
        "fix_copied": "已复制修复命令！" if is_zh else "Copied Fix Command!",
        "col_file": "文件与行号" if is_zh else "Source Location",
        "col_func": "函数" if is_zh else "Function",
        "col_mb": "活跃显存" if is_zh else "Active VRAM",
        "col_blocks": "张量块数" if is_zh else "Blocks",
        "col_code": "触发语句" if is_zh else "Statement",
    }

    payload = report.to_dict()
    safe_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")

    hotspots = []
    if report.snapshot_summary and report.snapshot_summary.get("culprits"):
        hotspots = report.snapshot_summary["culprits"]
    elif report.oom_report and report.oom_report.get("culprits"):
        hotspots = report.oom_report["culprits"]

    oom_detected = bool(
        (report.oom_report and report.oom_report.get("oom_detected"))
        or (report.snapshot_summary and report.snapshot_summary.get("oom_detected"))
    )
    oom_msg = ""
    culprit_py = ""
    if oom_detected:
        src = report.oom_report or report.snapshot_summary or {}
        oom_msg = f"{src.get('root_cause', 'OOM')}: {src.get('exception', '')}"
        if hotspots and str(hotspots[0].get("filename", "")).lower().endswith(".py"):
            culprit_py = str(hotspots[0]["filename"])

    hotspot_rows_html: list[str] = []
    for idx, c in enumerate(hotspots):
        loc = f"{Path(str(c.get('filename', ''))).name}:{c.get('line', 0)}"
        full_loc = f"{c.get('filename', '')}:{c.get('line', 0)}"
        ctx_lines = c.get("context_lines") or []
        ctx_html_parts = []
        for row in ctx_lines:
            cls = "ctx-line target" if row.get("is_target") else "ctx-line"
            ctx_html_parts.append(
                f'<div class="{cls}"><span class="ln">{int(row.get("line", 0)):4d}</span> '
                f'<code>{html.escape(str(row.get("text", "")))}</code></div>'
            )
        if not ctx_html_parts:
            ctx_html_parts.append(f'<div class="ctx-line"><code>{html.escape(full_loc)}</code></div>')
        hotspot_rows_html.append(
            f'<tr class="hotspot-row" tabindex="0" role="button" aria-expanded="false" '
            f'onclick="toggleCtx({idx}, this)" onkeydown="if(event.key===\'Enter\'||event.key===\' \'){{event.preventDefault();toggleCtx({idx}, this)}}">'
            f'<td title="{html.escape(full_loc)}"><strong>#{idx + 1}</strong> {html.escape(loc)}</td>'
            f'<td><code>{html.escape(str(c.get("function", "")))}()</code></td>'
            f'<td class="num">{float(c.get("total_mb", 0.0)):.2f} MiB</td>'
            f'<td class="num">{int(c.get("block_count", 0))}</td>'
            f'<td><code>{html.escape(str(c.get("code", ""))[:90])}</code></td>'
            f'</tr>'
            f'<tr id="ctx-{idx}" class="ctx-row" style="display:none;"><td colspan="5">'
            f'<div class="ctx-box"><div class="ctx-path">{html.escape(full_loc)}</div>{"".join(ctx_html_parts)}</div>'
            f'</td></tr>'
        )

    hotspots_section = (
        f'<div class="tbl-wrap"><table><thead><tr><th>{html.escape(labels["col_file"])}</th>'
        f'<th>{html.escape(labels["col_func"])}</th>'
        f'<th style="text-align:right">{html.escape(labels["col_mb"])}</th>'
        f'<th style="text-align:right">{html.escape(labels["col_blocks"])}</th>'
        f'<th>{html.escape(labels["col_code"])}</th></tr></thead>'
        f'<tbody>{"".join(hotspot_rows_html)}</tbody></table></div>'
        if hotspot_rows_html
        else f'<p class="muted">{html.escape(labels["no_hotspots"])}</p>'
    )

    fix_cmd = f"gpudoc fix {culprit_py} --verify" if culprit_py else ""
    fix_btn_html = (
        f'<div class="fix-cta"><code>{html.escape(fix_cmd)}</code>'
        f'<button class="btn" onclick="copyFix(this)" data-cmd="{html.escape(fix_cmd)}">{html.escape(labels["fix_copy"])}</button></div>'
        if fix_cmd
        else ""
    )
    oom_banner_html = (
        f'<div class="alert-oom" role="alert"><div><strong>{html.escape(labels["oom_banner"])}:</strong> {html.escape(oom_msg)}</div>{fix_btn_html}</div>'
        if oom_detected
        else ""
    )

    cmd_str = " ".join(report.command)
    exit_cls = "ok" if report.exit_code == 0 else "err"

    return f"""<!DOCTYPE html>
<html lang="{html.escape(lang)}">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{html.escape(labels["title"])}</title>
<style>
  :root {{
    color-scheme: dark;
    --bg: #080C14; --card: #0F172A; --elev: #172033; --border: #263349; --text: #F8FAFC;
    --muted: #94A3B8; --sky: #38BDF8; --green: #22C55E; --red: #EF4444; --amber: #F59E0B;
    --mono: "JetBrains Mono", ui-monospace, Menlo, Consolas, monospace;
    --sans: "IBM Plex Sans", ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; padding: 24px; background: var(--bg); color: var(--text); font-family: var(--sans); overflow-x: hidden; }}
  :focus-visible {{ outline: 2px solid var(--sky); outline-offset: 2px; }}
  @media (prefers-reduced-motion: reduce) {{ *, *::before, *::after {{ transition: none !important; }} }}
  .wrap {{ max-width: 1200px; margin: 0 auto; }}
  .header {{ display: flex; justify-content: space-between; align-items: center; gap: 16px; flex-wrap: wrap; margin-bottom: 18px; padding-bottom: 14px; border-bottom: 1px solid var(--border); }}
  h1 {{ margin: 0; font-size: 20px; font-weight: 600; color: var(--sky); }}
  .btn {{ background: var(--elev); color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 8px 14px; cursor: pointer; font-size: 13px; font-weight: 500; }}
  .btn:hover {{ border-color: var(--sky); color: var(--sky); }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px; margin-bottom: 16px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin-bottom: 16px; }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 12px 14px; }}
  .kpi .lbl {{ font-size: 12px; color: var(--muted); }}
  .kpi .val {{ font-size: 20px; font-weight: 700; margin-top: 4px; font-family: var(--mono); font-variant-numeric: tabular-nums; }}
  .ok {{ color: var(--green); }} .err {{ color: var(--red); }} .warn {{ color: var(--amber); }}
  .alert-oom {{ background: rgba(239,68,68,0.12); border: 1px solid rgba(239,68,68,0.5); color: #FEE2E2; padding: 14px 16px; border-radius: 10px; margin-bottom: 16px; font-size: 13px; display: grid; gap: 10px; }}
  .fix-cta {{ display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap; background: #070A11; border: 1px solid var(--border); border-radius: 8px; padding: 8px 12px; color: var(--sky); }}
  .cmd-line {{ font-family: var(--mono); font-size: 12px; color: var(--muted); word-break: break-all; margin-top: 4px; }}
  canvas {{ width: 100%; height: 320px; display: block; border-radius: 8px; background: #070A11; border: 1px solid #1B2538; }}
  .tooltip {{ margin-top: 10px; font-size: 12px; color: var(--muted); min-height: 20px; font-family: var(--mono); font-variant-numeric: tabular-nums; }}
  .tbl-wrap {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 9px 10px; border-bottom: 1px solid #1B2538; }}
  th {{ color: var(--muted); font-weight: 500; font-size: 12px; }}
  td.num {{ text-align: right; font-family: var(--mono); font-variant-numeric: tabular-nums; }}
  tr.hotspot-row {{ cursor: pointer; }}
  tr.hotspot-row:hover, tr.hotspot-row:focus-visible {{ background: rgba(56,189,248,0.09); }}
  .ctx-box {{ background: #070A11; border: 1px solid var(--border); border-radius: 8px; padding: 10px; font-family: var(--mono); font-size: 12px; }}
  .ctx-path {{ color: var(--muted); margin-bottom: 6px; font-size: 11px; }}
  .ctx-line {{ padding: 2px 6px; white-space: pre-wrap; }}
  .ctx-line.target {{ background: rgba(239,68,68,0.18); border-left: 3px solid var(--red); }}
  .ln {{ color: var(--muted); margin-right: 8px; user-select: none; }}
  .muted {{ color: var(--muted); }}
  code {{ font-family: var(--mono); }}
</style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <div>
      <h1>{html.escape(labels["title"])}</h1>
      <div class="cmd-line">{html.escape(labels["cmd"])}: <code>{html.escape(cmd_str)}</code></div>
    </div>
    <button class="btn" onclick="exportJson()">{html.escape(labels["export_btn"])}</button>
  </div>

  {oom_banner_html}

  <div class="kpis">
    <div class="kpi"><div class="lbl">{html.escape(labels["exit"])}</div><div class="val {exit_cls}">{report.exit_code}</div></div>
    <div class="kpi"><div class="lbl">{html.escape(labels["dur"])}</div><div class="val">{report.duration_s:.2f}s</div></div>
    <div class="kpi"><div class="lbl">{html.escape(labels["peak"])}</div><div class="val">{report.peak_vram_mb:.0f} / {report.vram_total_mb:.0f} MiB</div></div>
    <div class="kpi"><div class="lbl">{html.escape(labels["spill"])}</div><div class="val {"warn" if report.max_shared_spill_mb > 32 else ""}">{report.max_shared_spill_mb:.1f} MiB</div></div>
    <div class="kpi"><div class="lbl">{html.escape(labels["util"])}</div><div class="val">{report.avg_gpu_util:.1f}%</div></div>
  </div>

  <div class="card">
    <div style="font-weight:600; margin-bottom:10px;">{html.escape(labels["chart_hdr"])} — {html.escape(report.gpu_name)}</div>
    <canvas id="timeline"></canvas>
    <div id="hover-info" class="tooltip">Points: {len(report.points)}</div>
  </div>

  <div class="card">
    <div style="font-weight:600; margin-bottom:10px;">{html.escape(labels["hotspots_hdr"])}</div>
    {hotspots_section}
  </div>
</div>

<script id="gpudoc-trace-data" type="application/json">{safe_json}</script>
<script>
const TRACE_DATA = JSON.parse(document.getElementById("gpudoc-trace-data").textContent);
function toggleCtx(idx, trEl) {{
  const row = document.getElementById("ctx-" + idx);
  if (!row) return;
  const open = row.style.display === "none";
  row.style.display = open ? "table-row" : "none";
  if (trEl) trEl.setAttribute("aria-expanded", String(open));
}}
function copyFix(btn) {{
  const cmd = btn.getAttribute("data-cmd") || "";
  if (navigator.clipboard) navigator.clipboard.writeText(cmd);
  btn.textContent = {json.dumps(labels["fix_copied"], ensure_ascii=False)};
  setTimeout(() => {{ btn.textContent = {json.dumps(labels["fix_copy"], ensure_ascii=False)}; }}, 1500);
}}
function exportJson() {{
  const blob = new Blob([JSON.stringify(TRACE_DATA, null, 2)], {{type: "application/json"}});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "gpudoc_trace.json";
  a.click();
}}
(function drawChart() {{
  const canvas = document.getElementById("timeline");
  const info = document.getElementById("hover-info");
  if (!canvas || !canvas.getContext) return;
  const ctx = canvas.getContext("2d");
  const pts = TRACE_DATA.points || [];
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const W = canvas.clientWidth || 1140, H = 320;
  canvas.width = W * dpr; canvas.height = H * dpr;
  ctx.scale(dpr, dpr);
  const pad = {{l: 64, r: 54, t: 24, b: 32}};
  const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;

  function render(hoverIdx) {{
    ctx.clearRect(0, 0, W, H);
    ctx.strokeStyle = "#1B2538";
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {{
      const y = pad.t + (ph * i) / 4;
      ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
    }}
    if (pts.length === 0) {{
      ctx.fillStyle = "#94A3B8"; ctx.font = "14px sans-serif";
      ctx.fillText("No telemetry points recorded", pad.l + 20, pad.t + ph / 2);
      return;
    }}
    const maxT = Math.max(0.1, pts[pts.length - 1].t_s);
    const maxVram = Math.max(TRACE_DATA.vram_total_mb || 100, TRACE_DATA.peak_vram_mb || 100, 100);
    const xOf = (t) => pad.l + (t / maxT) * pw;
    const yVram = (v) => pad.t + ph - Math.min(1, Math.max(0, v / maxVram)) * ph;
    const yUtil = (u) => pad.t + ph - Math.min(1, Math.max(0, u / 100)) * ph;

    ctx.fillStyle = "#94A3B8"; ctx.font = "11px monospace";
    ctx.fillText(Math.round(maxVram) + " MiB", 6, pad.t + 10);
    ctx.fillText("0 MiB", 6, pad.t + ph);
    ctx.fillText("100%", W - pad.r + 8, pad.t + 10);
    ctx.fillText("0%", W - pad.r + 8, pad.t + ph);

    const grad = ctx.createLinearGradient(0, pad.t, 0, pad.t + ph);
    grad.addColorStop(0, "rgba(56,189,248,0.28)");
    grad.addColorStop(1, "rgba(56,189,248,0.01)");
    ctx.beginPath();
    pts.forEach((p, i) => {{
      const x = xOf(p.t_s), y = yVram(p.vram_mb);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }});
    ctx.strokeStyle = "#38BDF8"; ctx.lineWidth = 2.4; ctx.stroke();
    ctx.lineTo(xOf(pts[pts.length - 1].t_s), pad.t + ph);
    ctx.lineTo(xOf(pts[0].t_s), pad.t + ph);
    ctx.closePath(); ctx.fillStyle = grad; ctx.fill();

    ctx.beginPath();
    pts.forEach((p, i) => {{
      const x = xOf(p.t_s), y = yVram(p.shared_spill_mb);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }});
    ctx.strokeStyle = "#F59E0B"; ctx.lineWidth = 1.6; ctx.stroke();

    ctx.beginPath();
    pts.forEach((p, i) => {{
      const x = xOf(p.t_s), y = yUtil(p.gpu_util);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }});
    ctx.strokeStyle = "#22C55E"; ctx.lineWidth = 1.6; ctx.stroke();

    const oom = (TRACE_DATA.oom_report && TRACE_DATA.oom_report.oom_detected) || (TRACE_DATA.snapshot_summary && TRACE_DATA.snapshot_summary.oom_detected);
    if (oom && pts.length > 0) {{
      const mx = xOf(pts[pts.length - 1].t_s);
      ctx.save();
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = "#EF4444"; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(mx, pad.t); ctx.lineTo(mx, pad.t + ph); ctx.stroke();
      ctx.restore();
      ctx.fillStyle = "#EF4444"; ctx.font = "bold 11px sans-serif";
      ctx.fillText("OOM", Math.max(pad.l, mx - 28), pad.t + 14);
    }}

    if (hoverIdx >= 0 && hoverIdx < pts.length) {{
      const p = pts[hoverIdx];
      const hx = xOf(p.t_s);
      ctx.strokeStyle = "rgba(255,255,255,0.35)"; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(hx, pad.t); ctx.lineTo(hx, pad.t + ph); ctx.stroke();
      info.textContent = `t=${{p.t_s.toFixed(2)}}s | VRAM=${{p.vram_mb.toFixed(0)}} MiB | Spill=${{p.shared_spill_mb.toFixed(1)}} MiB | Util=${{p.gpu_util.toFixed(0)}}% | Temp=${{p.temp_c ?? "-"}}C`;
    }}
  }}
  render(-1);
  canvas.addEventListener("mousemove", (ev) => {{
    if (pts.length === 0) return;
    const rect = canvas.getBoundingClientRect();
    const rx = ((ev.clientX - rect.left) / rect.width) * W;
    const maxT = Math.max(0.1, pts[pts.length - 1].t_s);
    const targetT = ((rx - pad.l) / pw) * maxT;
    let best = 0, bestDist = Infinity;
    pts.forEach((p, i) => {{
      const d = Math.abs(p.t_s - targetT);
      if (d < bestDist) {{ bestDist = d; best = i; }}
    }});
    render(best);
  }});
}})();
</script>
</body>
</html>
"""


def run_trace(
    command: list[str],
    out_html: str = "gpudoc_trace.html",
    device_index: int = 0,
    interval_s: float = 0.25,
    lang: str = "en",
    boost: bool = False,
) -> TraceReport:
    """Execute ``command`` under GPU telemetry + PyTorch allocation tracing and write HTML."""
    resolved_cmd = normalize_command(command)
    gpu_info = get_gpu_info(device_index=device_index)

    hook_dir = str(Path(__file__).resolve().parent / "_hook_site")
    fd1, report_path = tempfile.mkstemp(prefix="gpudoc_oom_", suffix=".json")
    os.close(fd1)
    fd2, trace_path = tempfile.mkstemp(prefix="gpudoc_trace_", suffix=".json")
    os.close(fd2)
    for p in (report_path, trace_path):
        try:
            os.remove(p)
        except OSError:
            pass

    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{hook_dir}{os.pathsep}{existing_pp}" if existing_pp else hook_dir
    env["GPUDOC_HOOK_ACTIVE"] = "1"
    env["GPUDOC_REPORT_PATH"] = report_path
    env["GPUDOC_TRACE_PATH"] = trace_path

    points: list[TracePoint] = []
    stop_event = threading.Event()

    def _capture_point(t0: float, pid: Optional[int]) -> None:
        gpu_util, mem_util, used_mb, temp_c, power_w, sm_clk = _read_nvml_sample(device_index)
        shared_mb = 0.0
        if pid is not None and sys.platform == "win32":
            try:
                vmap = get_windows_process_vram(phys_index=device_index)
                if pid in vmap:
                    shared_mb = float(vmap[pid][1])
            except Exception:
                pass
        points.append(
            TracePoint(
                t_s=round(max(0.0, time.perf_counter() - t0), 3),
                vram_mb=round(used_mb, 1),
                shared_spill_mb=round(shared_mb, 1),
                gpu_util=round(gpu_util, 1),
                mem_util=round(mem_util, 1),
                temp_c=temp_c,
                power_w=power_w,
                sm_clock_mhz=sm_clk,
            )
        )

    with boost_context(device_index=device_index, enabled=boost):
        t0 = time.perf_counter()
        proc = subprocess.Popen(resolved_cmd, env=env)

        def _sampler() -> None:
            _capture_point(t0, proc.pid)
            while not stop_event.wait(max(0.05, interval_s)):
                _capture_point(t0, proc.pid)

        thread = threading.Thread(target=_sampler, daemon=True)
        thread.start()
        exit_code = proc.wait()
        stop_event.set()
        thread.join(timeout=1.5)
        duration_s = round(time.perf_counter() - t0, 2)
        if not points:
            _capture_point(t0, None)

    oom_report = None
    if os.path.isfile(report_path):
        try:
            with open(report_path, encoding="utf-8") as fh:
                oom_report = json.load(fh)
        except Exception:
            pass
        try:
            os.remove(report_path)
        except OSError:
            pass

    snapshot_summary = None
    if os.path.isfile(trace_path):
        try:
            with open(trace_path, encoding="utf-8") as fh:
                snapshot_summary = json.load(fh)
        except Exception:
            pass
        try:
            os.remove(trace_path)
        except OSError:
            pass

    peak_vram = max((p.vram_mb for p in points), default=0.0)
    max_spill = max((p.shared_spill_mb for p in points), default=0.0)
    avg_util = (sum(p.gpu_util for p in points) / len(points)) if points else 0.0

    out_file = Path(out_html).resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    report = TraceReport(
        command=resolved_cmd,
        exit_code=exit_code,
        duration_s=duration_s,
        gpu_name=gpu_info.name,
        vram_total_mb=float(gpu_info.total_mb),
        peak_vram_mb=peak_vram,
        max_shared_spill_mb=max_spill,
        avg_gpu_util=round(avg_util, 1),
        points=points,
        snapshot_summary=snapshot_summary,
        oom_report=oom_report,
        html_path=str(out_file),
    )
    out_file.write_text(render_trace_html(report, lang=lang), encoding="utf-8")
    return report
