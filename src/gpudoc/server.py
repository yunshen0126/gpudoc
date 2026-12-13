"""Zero-dependency Multi-GPU Web Cockpit & Telemetry API (`gpudoc serve`)."""

from __future__ import annotations

import collections
import hmac
import json
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Optional

from gpudoc import __version__
from gpudoc.booster import clean_vram
from gpudoc.scanner import get_gpu_count, scan_all_gpus
from gpudoc.watcher import _read_nvml_sample

_DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>gpudoc serve — Live GPU Cockpit</title>
<style>
  :root {
    --bg: #0d1117; --card: #161b22; --border: #30363d; --text: #e6edf3;
    --muted: #8b949e; --blue: #58a6ff; --green: #3fb950; --red: #f85149; --amber: #d29922;
  }
  * { box-sizing: border-box; }
  body { margin: 0; padding: 20px; background: var(--bg); color: var(--text); font-family: ui-sans-serif, system-ui, sans-serif; }
  .wrap { max-width: 1200px; margin: 0 auto; }
  .top { display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; margin-bottom: 16px; }
  h1 { margin: 0; font-size: 20px; color: var(--blue); }
  .actions { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
  select.btn { padding: 7px 10px; }
  .btn { background: #21262d; color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 8px 14px; cursor: pointer; font-size: 13px; }
  .btn.primary { border-color: var(--blue); color: var(--blue); }
  .btn:hover { background: #30363d; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 14px; margin-bottom: 16px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 15px; }
  .bar-bg { width: 100%; height: 10px; background: #0b0f14; border-radius: 6px; overflow: hidden; margin: 8px 0; }
  .bar-fill { height: 100%; background: var(--blue); transition: width 0.3s ease; }
  .meta { font-size: 12px; color: var(--muted); display: flex; justify-content: space-between; }
  canvas { width: 100%; height: 180px; display: block; background: #0b0f14; border-radius: 6px; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 8px; }
  th, td { text-align: left; padding: 8px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); }
  .tag { padding: 2px 6px; border-radius: 4px; font-size: 11px; font-weight: 600; background: #21262d; }
  .tag.ASSASSIN, .tag.HIGH { color: var(--red); }
  .tag.AI { color: var(--blue); }
  .tag.APP { color: var(--amber); }
  .status-msg { font-size: 12px; color: var(--green); min-height: 18px; }
</style>
</head>
<body>
<div class="wrap">
  <div class="top">
    <div>
      <h1 id="hdr-title">gpudoc serve — Live GPU Cockpit</h1>
      <div id="status-msg" class="status-msg">Connecting...</div>
    </div>
    <div class="actions">
      <button id="btn-lang" class="btn" onclick="toggleLang()">中文 / EN</button>
      <button id="btn-clean" class="btn primary" onclick="triggerClean(false)">Clean Background VRAM</button>
      <button id="btn-aggr" class="btn" onclick="triggerClean(true)">Aggressive Clean</button>
    </div>
  </div>
  <div id="gpu-cards" class="grid"></div>
  <div class="card" style="margin-bottom:16px;">
    <div style="display:flex; justify-content:space-between; align-items:center; gap:8px; margin-bottom:8px;">
      <div id="chart-title" style="font-weight:600;">GPU VRAM &amp; Utilization History (60s window)</div>
      <select id="gpu-select" class="btn" onchange="refreshStatus()"></select>
    </div>
    <canvas id="spark" width="1140" height="180"></canvas>
  </div>
  <div class="card">
    <div id="proc-title" style="font-weight:600;">Active GPU Processes</div>
    <table><thead><tr id="proc-hdr"><th>GPU</th><th>PID</th><th>Process</th><th>Dedicated</th><th>Shared</th><th>Tag</th></tr></thead>
    <tbody id="proc-body"></tbody></table>
  </div>
</div>
<script>
const URL_PARAMS = new URLSearchParams(window.location.search);
const TOKEN = URL_PARAMS.get("token") || "";
let CUR_LANG = "__GPUDOC_LANG__" === "zh" ? "zh" : "en";
const I18N = {
  zh: {
    title: "gpudoc serve — 多卡实时显存指挥舱",
    clean: "优雅清理后台显存",
    aggr: "深度清理（含僵尸进程）",
    chart: "显卡显存与利用率历史曲线（60 点环形窗口）",
    procs: "活跃 GPU 进程列表",
    cols: ["显卡", "PID", "进程名", "专有显存", "共享溢出", "分类"],
    none: "暂无活跃 GPU 进程",
    updated: "最近刷新：",
    cleaned: "清理完成：净释放 +",
    authErr: "鉴权失败：",
    disconn: "连接断开：",
  },
  en: {
    title: "gpudoc serve — Live GPU Cockpit",
    clean: "Clean Background VRAM",
    aggr: "Aggressive Clean",
    chart: "GPU VRAM & Utilization History (60s window)",
    procs: "Active GPU Processes",
    cols: ["GPU", "PID", "Process", "Dedicated", "Shared", "Tag"],
    none: "No active GPU processes",
    updated: "Updated: ",
    cleaned: "Cleaned: +",
    authErr: "Auth error: ",
    disconn: "Disconnected: ",
  }
};
function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
}
function applyI18n() {
  const L = I18N[CUR_LANG] || I18N.en;
  document.getElementById("hdr-title").textContent = L.title;
  document.getElementById("btn-clean").textContent = L.clean;
  document.getElementById("btn-aggr").textContent = L.aggr;
  document.getElementById("chart-title").textContent = L.chart;
  document.getElementById("proc-title").textContent = L.procs;
  document.getElementById("proc-hdr").innerHTML = L.cols.map(c => `<th>${esc(c)}</th>`).join("");
}
function toggleLang() {
  CUR_LANG = CUR_LANG === "zh" ? "en" : "zh";
  applyI18n();
  refreshStatus();
}
function apiHeaders() {
  const h = {"Content-Type": "application/json"};
  if (TOKEN) h["Authorization"] = "Bearer " + TOKEN;
  return h;
}
function drawSpark(history) {
  const c = document.getElementById("spark");
  if (!c || !c.getContext) return;
  const ctx = c.getContext("2d");
  const W = c.width, H = c.height;
  ctx.clearRect(0, 0, W, H);
  if (!history || history.length === 0) return;
  const maxMem = Math.max(1024, ...history.map(p => p.vram_used_mb || 0));
  const xOf = i => (history.length === 1 ? W / 2 : (i / (history.length - 1)) * (W - 20) + 10);
  ctx.beginPath();
  history.forEach((p, i) => {
    const x = xOf(i), y = H - 14 - ((p.vram_used_mb || 0) / maxMem) * (H - 28);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.strokeStyle = "#58a6ff"; ctx.lineWidth = 2; ctx.stroke();
  ctx.beginPath();
  history.forEach((p, i) => {
    const x = xOf(i), y = H - 14 - ((p.gpu_util || 0) / 100) * (H - 28);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.strokeStyle = "#3fb950"; ctx.lineWidth = 1.6; ctx.stroke();
}
async function refreshStatus() {
  const L = I18N[CUR_LANG] || I18N.en;
  try {
    const res = await fetch("/api/status" + (TOKEN ? "?token=" + encodeURIComponent(TOKEN) : ""), {headers: apiHeaders()});
    if (!res.ok) { document.getElementById("status-msg").textContent = L.authErr + res.status; return; }
    const data = await res.json();
    document.getElementById("status-msg").textContent = L.updated + new Date(data.timestamp * 1000).toLocaleTimeString();
    const sel = document.getElementById("gpu-select");
    const gpus = data.gpus || [];
    if (sel.options.length !== gpus.length) {
      const prev = sel.value;
      sel.innerHTML = gpus.map(g => {
        const idx = (g.device || {}).index ?? 0;
        const nm = (g.device || {}).name || "GPU";
        return `<option value="${idx}">GPU ${idx}: ${esc(nm)}</option>`;
      }).join("");
      if (prev && Array.from(sel.options).some(o => o.value === prev)) sel.value = prev;
    }
    const cards = document.getElementById("gpu-cards");
    cards.innerHTML = "";
    const rows = [];
    gpus.forEach(g => {
      const dev = g.device || {};
      const pct = dev.total_mb > 0 ? Math.min(100, (dev.used_mb / dev.total_mb) * 100) : 0;
      const div = document.createElement("div");
      div.className = "card";
      div.innerHTML = `<div style="font-weight:700;">GPU ${dev.index}: ${esc(dev.name || "GPU")}</div>
        <div class="bar-bg"><div class="bar-fill" style="width:${pct.toFixed(1)}%"></div></div>
        <div class="meta"><span>VRAM: ${Math.round(dev.used_mb || 0)} / ${Math.round(dev.total_mb || 0)} MiB</span><span>Util: ${dev.utilization_pct ?? "-"}% | ${dev.temperature_c ?? "-"}C</span></div>`;
      cards.appendChild(div);
      (g.processes || []).slice(0, 12).forEach(p => {
        const pidStr = p.pid ?? (p.pids || []).join(",");
        rows.push(`<tr><td>${dev.index}</td><td>${esc(pidStr)}</td><td>${esc(p.name)}</td><td>${(p.dedicated_mb || 0).toFixed(1)} MiB</td><td>${(p.shared_mb || 0).toFixed(1)} MiB</td><td><span class="tag">${esc(p.category || p.tag || "")}</span></td></tr>`);
      });
    });
    document.getElementById("proc-body").innerHTML = rows.join("") || `<tr><td colspan="6">${esc(L.none)}</td></tr>`;
    const activeGpu = sel.value || "0";
    const byGpu = data.history_by_gpu || {};
    drawSpark(byGpu[activeGpu] || data.history || []);
  } catch (e) {
    document.getElementById("status-msg").textContent = L.disconn + e;
  }
}
async function triggerClean(aggressive) {
  const L = I18N[CUR_LANG] || I18N.en;
  const res = await fetch("/api/clean" + (TOKEN ? "?token=" + encodeURIComponent(TOKEN) : ""), {
    method: "POST", headers: apiHeaders(), body: JSON.stringify({aggressive})
  });
  const data = await res.json();
  document.getElementById("status-msg").textContent = `${L.cleaned}${data.net_freed_mb || 0} MiB`;
  refreshStatus();
}
applyI18n();
refreshStatus();
setInterval(refreshStatus, 1500);
</script>
</body>
</html>
"""


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    token: Optional[str] = None,
    lang: str = "en",
    poll_interval_s: float = 1.0,
) -> tuple[ThreadingHTTPServer, threading.Event, threading.Thread]:
    """Build a ThreadingHTTPServer + background GPU telemetry collector without blocking."""
    lock = threading.Lock()
    history: collections.deque[dict[str, Any]] = collections.deque(maxlen=60)
    history_by_gpu: dict[str, collections.deque[dict[str, Any]]] = {}
    cached_scans: list[dict[str, Any]] = []
    stop_event = threading.Event()

    def _collect_once() -> None:
        scans = scan_all_gpus()
        now_ts = round(time.time(), 2)
        per_gpu_points: dict[str, dict[str, Any]] = {}
        for s in scans:
            idx = int(s.device.index)
            g_util, _m, used_mb, temp_c, pwr_w, _clk = _read_nvml_sample(idx)
            per_gpu_points[str(idx)] = {
                "ts": now_ts,
                "vram_used_mb": round(used_mb, 1),
                "gpu_util": round(g_util, 1),
                "temp_c": temp_c,
                "power_w": pwr_w,
            }
        point0 = per_gpu_points.get("0") or {
            "ts": now_ts,
            "vram_used_mb": 0.0,
            "gpu_util": 0.0,
            "temp_c": None,
            "power_w": None,
        }
        with lock:
            history.append(point0)
            for k, pt in per_gpu_points.items():
                buf = history_by_gpu.setdefault(k, collections.deque(maxlen=60))
                buf.append(pt)
            cached_scans[:] = [s.to_dict() for s in scans]

    # Seed initial data synchronously so first HTTP call sees valid telemetry immediately
    try:
        _collect_once()
    except Exception:
        pass

    def _collector_loop() -> None:
        while not stop_event.wait(max(0.2, poll_interval_s)):
            try:
                _collect_once()
            except Exception:
                pass

    collector_thread = threading.Thread(target=_collector_loop, daemon=True)
    collector_thread.start()

    class CockpitHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _is_authorized(self, parsed_path: urllib.parse.ParseResult) -> bool:
            if not token:
                return True
            auth = self.headers.get("Authorization", "")
            if auth.startswith("Bearer ") and hmac.compare_digest(auth[7:], token):
                return True
            qs = urllib.parse.parse_qs(parsed_path.query)
            q_tok = (qs.get("token") or [""])[0]
            return bool(q_tok and hmac.compare_digest(q_tok, token))

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                rendered = _DASHBOARD_HTML.replace("__GPUDOC_LANG__", "zh" if lang == "zh" else "en")
                raw = rendered.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if parsed.path.startswith("/api/") and not self._is_authorized(parsed):
                self._send_json(401, {"error": "unauthorized"})
                return

            if parsed.path == "/api/health":
                self._send_json(200, {"status": "ok", "version": __version__, "gpus": get_gpu_count()})
                return

            if parsed.path == "/api/status":
                with lock:
                    gpus_snap = list(cached_scans)
                    hist_snap = list(history)
                    by_gpu_snap = {k: list(v) for k, v in history_by_gpu.items()}
                self._send_json(
                    200,
                    {
                        "timestamp": time.time(),
                        "version": __version__,
                        "gpus": gpus_snap,
                        "history": hist_snap,
                        "history_by_gpu": by_gpu_snap,
                    },
                )
                return

            self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path.startswith("/api/") and not self._is_authorized(parsed):
                self._send_json(401, {"error": "unauthorized"})
                return

            if parsed.path == "/api/clean":
                length = int(self.headers.get("Content-Length", "0") or 0)
                body_data: dict[str, Any] = {}
                if length > 0:
                    try:
                        body_data = json.loads(self.rfile.read(length).decode("utf-8"))
                    except Exception:
                        body_data = {}
                aggressive = bool(body_data.get("aggressive", False))
                rep = clean_vram(
                    dry_run=bool(body_data.get("dry_run", False)),
                    include_zombies=aggressive,
                    yes=aggressive,
                )
                try:
                    _collect_once()
                except Exception:
                    pass
                self._send_json(200, rep.to_dict())
                return

            self._send_json(404, {"error": "not_found"})

    httpd = ThreadingHTTPServer((host, port), CockpitHandler)
    return httpd, stop_event, collector_thread


def serve_dashboard(
    host: str = "127.0.0.1",
    port: int = 8765,
    token: Optional[str] = None,
    lang: str = "en",
) -> None:
    """Start the blocking Web Cockpit HTTP server until KeyboardInterrupt."""
    httpd, stop_event, collector_thread = create_server(host=host, port=port, token=token, lang=lang)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        httpd.shutdown()
        httpd.server_close()
        collector_thread.join(timeout=1.0)
