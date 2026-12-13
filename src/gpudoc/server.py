"""Zero-dependency Multi-GPU OLED Hardware Web Cockpit & REST API (`gpudoc serve`)."""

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
from gpudoc.estimator import estimate_can_i_run
from gpudoc.launcher import build_launch_plan
from gpudoc.scanner import get_gpu_count, scan_all_gpus
from gpudoc.watcher import _read_nvml_sample

_DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>gpudoc serve — Precision GPU Instrument</title>
<style>
  :root {
    color-scheme: dark;
    --bg: #080C14;
    --surface: #0F172A;
    --elev: #172033;
    --border: #263349;
    --text: #F8FAFC;
    --muted: #94A3B8;
    --sky: #38BDF8;
    --green: #22C55E;
    --amber: #F59E0B;
    --red: #EF4444;
    --mono: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    --sans: "IBM Plex Sans", ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0; background: var(--bg); color: var(--text);
    font-family: var(--sans); overflow-x: hidden;
    -webkit-font-smoothing: antialiased;
  }
  :focus-visible { outline: 2px solid var(--sky); outline-offset: 2px; }
  @media (prefers-reduced-motion: reduce) { *, *::before, *::after { transition: none !important; animation: none !important; } }
  .wrap { max-width: 1280px; margin: 0 auto; padding: 20px 24px 40px; }
  .topbar {
    display: flex; justify-content: space-between; align-items: center; gap: 14px; flex-wrap: wrap;
    padding-bottom: 16px; border-bottom: 1px solid var(--border); margin-bottom: 18px;
  }
  .brand { display: flex; align-items: center; gap: 12px; min-width: 0; }
  .logo {
    width: 36px; height: 36px; border-radius: 9px; background: linear-gradient(135deg, rgba(56,189,248,.18), rgba(34,197,94,.16));
    border: 1px solid var(--border); display: grid; place-items: center; flex-shrink: 0;
  }
  h1 { margin: 0; font-size: 18px; font-weight: 600; letter-spacing: -0.01em; }
  .live-pill {
    display: inline-flex; align-items: center; gap: 6px; font-size: 12px; color: var(--muted);
    font-family: var(--mono); font-variant-numeric: tabular-nums; margin-top: 2px;
  }
  .dot { width: 7px; height: 7px; border-radius: 50%; background: var(--green); box-shadow: 0 0 8px var(--green); }
  .actions { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
  .btn, .input, select.btn {
    background: var(--surface); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 8px 13px; font-size: 13px; font-family: inherit;
    transition: border-color 150ms ease, background-color 150ms ease;
  }
  .btn { cursor: pointer; display: inline-flex; align-items: center; gap: 6px; font-weight: 500; touch-action: manipulation; }
  .btn:hover { background: var(--elev); border-color: #3B4D6B; }
  .btn.primary { border-color: rgba(56,189,248,.55); color: var(--sky); }
  .btn.danger { border-color: rgba(239,68,68,.55); color: #FCA5A5; }
  .grid-gpus { display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr)); gap: 14px; margin-bottom: 16px; }
  .card { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 16px; }
  .card-hdr { display: flex; justify-content: space-between; align-items: center; gap: 10px; margin-bottom: 10px; flex-wrap: wrap; }
  .card-title { font-size: 14px; font-weight: 600; display: flex; align-items: center; gap: 8px; }
  .bar-bg { width: 100%; height: 8px; background: var(--bg); border-radius: 99px; overflow: hidden; margin: 10px 0; border: 1px solid #1E293B; }
  .bar-fill { height: 100%; background: linear-gradient(90deg, var(--sky), #22C55E); transition: width 220ms ease; }
  .kpi-row { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 8px; margin-top: 8px; }
  .mini-kpi { background: var(--elev); border-radius: 8px; padding: 8px 10px; }
  .mini-kpi .k { font-size: 11px; color: var(--muted); }
  .mini-kpi .v { font-size: 14px; font-weight: 600; font-family: var(--mono); font-variant-numeric: tabular-nums; margin-top: 2px; }
  .split { display: grid; grid-template-columns: 1.55fr 1fr; gap: 16px; margin-bottom: 16px; }
  @media (max-width: 980px) { .split { grid-template-columns: 1fr; } }
  canvas { width: 100%; height: 220px; display: block; background: #070A11; border-radius: 8px; border: 1px solid #1B2538; }
  .legend { display: flex; gap: 14px; font-size: 12px; color: var(--muted); margin-top: 8px; font-family: var(--mono); flex-wrap: wrap; }
  .sw { display: inline-flex; align-items: center; gap: 6px; }
  .sw i { width: 10px; height: 3px; border-radius: 2px; display: inline-block; }
  .calc-row { display: flex; gap: 8px; margin-bottom: 10px; }
  .input { flex: 1; min-width: 0; font-family: var(--mono); }
  .chips { display: flex; gap: 6px; flex-wrap: wrap; margin-bottom: 12px; }
  .chip { background: var(--elev); color: var(--muted); border: 1px solid var(--border); border-radius: 99px; padding: 4px 10px; font-size: 12px; font-family: var(--mono); cursor: pointer; }
  .chip:hover { color: var(--text); border-color: var(--sky); }
  .scen-list { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; margin-bottom: 10px; }
  .scen { background: var(--elev); border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; font-size: 12px; }
  .scen .top { display: flex; justify-content: space-between; align-items: center; gap: 6px; }
  .badge { padding: 2px 7px; border-radius: 5px; font-size: 11px; font-weight: 600; font-family: var(--mono); }
  .b-ok { background: rgba(34,197,94,.16); color: #4ADE80; }
  .b-tight { background: rgba(245,158,11,.16); color: #FBBF24; }
  .b-oom { background: rgba(239,68,68,.16); color: #F87171; }
  .b-ai { background: rgba(56,189,248,.16); color: var(--sky); }
  .b-sys { background: rgba(148,163,184,.12); color: var(--muted); }
  .cmd-box {
    background: #070A11; border: 1px solid var(--border); border-radius: 8px; padding: 9px 11px;
    font-family: var(--mono); font-size: 12px; color: var(--sky); word-break: break-all;
    display: flex; justify-content: space-between; align-items: center; gap: 8px;
  }
  .tbl-wrap { overflow-x: auto; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { text-align: left; padding: 9px 10px; border-bottom: 1px solid #1B2538; }
  th { color: var(--muted); font-weight: 500; font-size: 12px; }
  td.num { font-family: var(--mono); font-variant-numeric: tabular-nums; text-align: right; }
  .confirm-bar {
    display: none; align-items: center; gap: 8px; background: rgba(239,68,68,.12);
    border: 1px solid rgba(239,68,68,.45); border-radius: 8px; padding: 6px 10px; font-size: 12px;
  }
</style>
</head>
<body>
<div class="wrap">
  <header class="topbar">
    <div class="brand">
      <div class="logo" aria-hidden="true">
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#38BDF8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3"/></svg>
      </div>
      <div>
        <h1 id="hdr-title">gpudoc — Live GPU Instrument</h1>
        <div id="status-msg" class="live-pill" aria-live="polite"><span class="dot" aria-hidden="true"></span><span>Connecting…</span></div>
      </div>
    </div>
    <div class="actions">
      <div id="confirm-bar" class="confirm-bar" role="alert">
        <span id="confirm-txt">Kill zombies too?</span>
        <button class="btn danger" onclick="confirmAggressiveClean(true)" id="btn-confirm-yes">Confirm</button>
        <button class="btn" onclick="confirmAggressiveClean(false)" id="btn-confirm-no">Cancel</button>
      </div>
      <button id="btn-lang" class="btn" onclick="toggleLang()" aria-label="Switch Language">中文 / EN</button>
      <button id="btn-clean" class="btn primary" onclick="triggerClean(false)">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><path d="M3 6h18M8 6V4h8v2M19 6l-1 14H6L5 6"/></svg>
        <span id="lbl-clean">Clean Background</span>
      </button>
      <button id="btn-aggr" class="btn danger" onclick="askAggressiveClean()">
        <span id="lbl-aggr">Deep Clean</span>
      </button>
    </div>
  </header>

  <section id="gpu-cards" class="grid-gpus" aria-label="GPU Telemetry Cards"></section>

  <div class="split">
    <section class="card">
      <div class="card-hdr">
        <div id="chart-title" class="card-title">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#38BDF8" stroke-width="2" aria-hidden="true"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>
          <span id="lbl-chart">VRAM &amp; Compute Oscilloscope (60 samples)</span>
        </div>
        <select id="gpu-select" class="btn" aria-label="Select GPU" onchange="refreshStatus()"></select>
      </div>
      <canvas id="spark" aria-label="VRAM and GPU utilization timeline chart"></canvas>
      <div class="legend">
        <span class="sw"><i style="background:#38BDF8"></i><span id="leg-vram">VRAM Used (MiB)</span></span>
        <span class="sw"><i style="background:#22C55E"></i><span id="leg-util">GPU Util (%)</span></span>
      </div>
    </section>

    <section class="card">
      <div class="card-hdr">
        <div class="card-title">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#22C55E" stroke-width="2" aria-hidden="true"><polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/></svg>
          <span id="lbl-calc">Instant Model Fit &amp; Launch</span>
        </div>
      </div>
      <div class="calc-row">
        <input id="model-input" class="input" type="text" value="qwen3-8b" aria-label="Model name or HuggingFace ID" placeholder="qwen3-8b or org/model…" autocomplete="off" spellcheck="false" onkeydown="if(event.key==='Enter') runCanCheck()" />
        <button id="btn-check" class="btn primary" onclick="runCanCheck()">Check</button>
      </div>
      <div class="chips">
        <button class="chip" onclick="pickModel('qwen3-8b')">qwen3-8b</button>
        <button class="chip" onclick="pickModel('deepseek-r1-14b')">deepseek-r1-14b</button>
        <button class="chip" onclick="pickModel('gemma3-12b')">gemma3-12b</button>
        <button class="chip" onclick="pickModel('qwen3-30b-a3b')">qwen3-30b-a3b</button>
      </div>
      <div id="can-result"></div>
    </section>
  </div>

  <section class="card">
    <div class="card-hdr">
      <div class="card-title">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#F59E0B" stroke-width="2" aria-hidden="true"><path d="M4 6h16M4 12h16M4 18h10"/></svg>
        <span id="lbl-procs">Active GPU Processes</span>
      </div>
      <input id="proc-filter" class="input" style="max-width:260px;" type="search" aria-label="Filter GPU processes" placeholder="Filter PID or process…" oninput="renderProcessTable()" />
    </div>
    <div class="tbl-wrap">
      <table>
        <thead><tr id="proc-hdr"></tr></thead>
        <tbody id="proc-body"></tbody>
      </table>
    </div>
  </section>
</div>

<script>
const URL_PARAMS = new URLSearchParams(window.location.search);
const TOKEN = URL_PARAMS.get("token") || "";
let CUR_LANG = "__GPUDOC_LANG__" === "zh" ? "zh" : "en";
let LAST_DATA = null;

const I18N = {
  zh: {
    title: "gpudoc — 多卡实时显存精密仪表盘",
    clean: "优雅清场",
    aggr: "深度清理",
    confirmTxt: "将清理闲置与僵尸计算进程，确认？",
    confirmYes: "确认执行",
    confirmNo: "取消",
    chart: "显卡显存与利用率实时示波器（60 点窗口）",
    legVram: "已用显存 (MiB)",
    legUtil: "GPU 利用率 (%)",
    calc: "显存算命 & 最优启动命令",
    check: "测算",
    copy: "复制命令",
    copied: "已复制",
    procs: "活跃 GPU 进程归因",
    filterPh: "搜索 PID / 进程名…",
    cols: ["显卡", "PID", "进程名", "专有显存", "共享溢出", "分类"],
    none: "暂无匹配的 GPU 进程",
    updated: "实时同步 ",
    cleaned: "清理完成：净释放 +",
    authErr: "鉴权失败：",
    disconn: "连接断开：",
    used: "已用", free: "空闲", util: "利用率", temp: "温度",
    maxCtx: "Q4 最大上下文",
  },
  en: {
    title: "gpudoc — Precision Live GPU Instrument",
    clean: "Clean Background",
    aggr: "Deep Clean",
    confirmTxt: "Terminate suspected zombie compute processes?",
    confirmYes: "Confirm",
    confirmNo: "Cancel",
    chart: "VRAM & Compute Oscilloscope (60 samples)",
    legVram: "VRAM Used (MiB)",
    legUtil: "GPU Util (%)",
    calc: "Instant Model Fit & Launch",
    check: "Check",
    copy: "Copy",
    copied: "Copied",
    procs: "Active GPU Processes",
    filterPh: "Filter PID or process…",
    cols: ["GPU", "PID", "Process", "Dedicated", "Shared", "Tag"],
    none: "No matching GPU processes",
    updated: "Synced ",
    cleaned: "Reclaimed +",
    authErr: "Auth error: ",
    disconn: "Disconnected: ",
    used: "Used", free: "Free", util: "Util", temp: "Temp",
    maxCtx: "Max Q4 Context",
  }
};

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
}
function apiUrl(path) {
  return path + (TOKEN ? (path.includes("?") ? "&" : "?") + "token=" + encodeURIComponent(TOKEN) : "");
}
function apiHeaders() {
  const h = {"Content-Type": "application/json"};
  if (TOKEN) h["Authorization"] = "Bearer " + TOKEN;
  return h;
}
function setStatus(txt, ok = true) {
  const el = document.getElementById("status-msg");
  const color = ok ? "#22C55E" : "#EF4444";
  el.innerHTML = `<span class="dot" style="background:${color};box-shadow:0 0 8px ${color}" aria-hidden="true"></span><span>${esc(txt)}</span>`;
}
function applyI18n() {
  const L = I18N[CUR_LANG] || I18N.en;
  document.getElementById("hdr-title").textContent = L.title;
  document.getElementById("lbl-clean").textContent = L.clean;
  document.getElementById("lbl-aggr").textContent = L.aggr;
  document.getElementById("confirm-txt").textContent = L.confirmTxt;
  document.getElementById("btn-confirm-yes").textContent = L.confirmYes;
  document.getElementById("btn-confirm-no").textContent = L.confirmNo;
  document.getElementById("lbl-chart").textContent = L.chart;
  document.getElementById("leg-vram").textContent = L.legVram;
  document.getElementById("leg-util").textContent = L.legUtil;
  document.getElementById("lbl-calc").textContent = L.calc;
  document.getElementById("btn-check").textContent = L.check;
  document.getElementById("lbl-procs").textContent = L.procs;
  document.getElementById("proc-filter").placeholder = L.filterPh;
  document.getElementById("proc-hdr").innerHTML = L.cols.map((c, i) => `<th style="${i>=3&&i<=4?'text-align:right':''}">${esc(c)}</th>`).join("");
}
function toggleLang() {
  CUR_LANG = CUR_LANG === "zh" ? "en" : "zh";
  applyI18n();
  if (LAST_DATA) renderDashboard(LAST_DATA);
  runCanCheck();
}
function askAggressiveClean() { document.getElementById("confirm-bar").style.display = "flex"; }
function confirmAggressiveClean(ok) {
  document.getElementById("confirm-bar").style.display = "none";
  if (ok) triggerClean(true);
}
function drawSpark(history, totalMb) {
  const c = document.getElementById("spark");
  if (!c || !c.getContext) return;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const cssW = c.clientWidth || 720, cssH = 220;
  c.width = cssW * dpr; c.height = cssH * dpr;
  const ctx = c.getContext("2d");
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, cssW, cssH);

  const pad = {l: 54, r: 42, t: 16, b: 24};
  const pw = cssW - pad.l - pad.r, ph = cssH - pad.t - pad.b;
  ctx.strokeStyle = "#1B2538"; ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const y = pad.t + (ph * i) / 4;
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(cssW - pad.r, y); ctx.stroke();
  }
  if (!history || history.length === 0) return;
  const maxMem = Math.max(totalMb || 1024, ...history.map(p => p.vram_used_mb || 0));
  const xOf = i => (history.length === 1 ? pad.l + pw / 2 : pad.l + (i / (history.length - 1)) * pw);
  const yMem = m => pad.t + ph - Math.min(1, (m || 0) / maxMem) * ph;
  const yUtil = u => pad.t + ph - Math.min(1, (u || 0) / 100) * ph;

  ctx.fillStyle = "#94A3B8"; ctx.font = "11px monospace";
  ctx.fillText(Math.round(maxMem) + "M", 4, pad.t + 9);
  ctx.fillText("0M", 4, pad.t + ph);
  ctx.fillText("100%", cssW - pad.r + 6, pad.t + 9);
  ctx.fillText("0%", cssW - pad.r + 6, pad.t + ph);

  // VRAM Area Fill
  const grad = ctx.createLinearGradient(0, pad.t, 0, pad.t + ph);
  grad.addColorStop(0, "rgba(56,189,248,0.28)");
  grad.addColorStop(1, "rgba(56,189,248,0.01)");
  ctx.beginPath();
  history.forEach((p, i) => {
    const x = xOf(i), y = yMem(p.vram_used_mb);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.strokeStyle = "#38BDF8"; ctx.lineWidth = 2.2; ctx.stroke();
  ctx.lineTo(xOf(history.length - 1), pad.t + ph);
  ctx.lineTo(xOf(0), pad.t + ph);
  ctx.closePath(); ctx.fillStyle = grad; ctx.fill();

  // GPU Util Line
  ctx.beginPath();
  history.forEach((p, i) => {
    const x = xOf(i), y = yUtil(p.gpu_util);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.strokeStyle = "#22C55E"; ctx.lineWidth = 1.7; ctx.stroke();
}
function renderProcessTable() {
  const L = I18N[CUR_LANG] || I18N.en;
  const q = (document.getElementById("proc-filter").value || "").trim().toLowerCase();
  const gpus = (LAST_DATA && LAST_DATA.gpus) || [];
  const rows = [];
  gpus.forEach(g => {
    const idx = (g.device || {}).index ?? 0;
    (g.processes || []).slice(0, 24).forEach(p => {
      const pidStr = String(p.pid ?? (p.pids || []).join(","));
      const cat = String(p.category || p.tag || "");
      if (q && !String(p.name || "").toLowerCase().includes(q) && !pidStr.includes(q) && !cat.toLowerCase().includes(q)) return;
      const bCls = cat.includes("high") ? "b-oom" : (cat.includes("ai") ? "b-ai" : (cat.includes("app") ? "b-tight" : "b-sys"));
      rows.push(`<tr>
        <td>${idx}</td>
        <td style="font-family:var(--mono)">${esc(pidStr)}</td>
        <td><strong>${esc(p.name)}</strong></td>
        <td class="num">${(p.dedicated_mb || 0).toFixed(1)} MiB</td>
        <td class="num">${(p.shared_mb || 0).toFixed(1)} MiB</td>
        <td><span class="badge ${bCls}">${esc(cat)}</span></td>
      </tr>`);
    });
  });
  document.getElementById("proc-body").innerHTML = rows.join("") || `<tr><td colspan="6" style="color:var(--muted)">${esc(L.none)}</td></tr>`;
}
function renderDashboard(data) {
  LAST_DATA = data;
  const L = I18N[CUR_LANG] || I18N.en;
  const sel = document.getElementById("gpu-select");
  const gpus = data.gpus || [];
  if (sel.options.length !== gpus.length) {
    const prev = sel.value;
    sel.innerHTML = gpus.map(g => {
      const d = g.device || {};
      return `<option value="${d.index ?? 0}">GPU ${d.index ?? 0}: ${esc(d.name || "GPU")}</option>`;
    }).join("");
    if (prev && Array.from(sel.options).some(o => o.value === prev)) sel.value = prev;
  }
  const cards = document.getElementById("gpu-cards");
  cards.innerHTML = "";
  let activeTotalMb = 12288;
  const activeGpu = sel.value || "0";
  gpus.forEach(g => {
    const dev = g.device || {};
    if (String(dev.index ?? 0) === activeGpu && dev.total_mb) activeTotalMb = dev.total_mb;
    const pct = dev.total_mb > 0 ? Math.min(100, (dev.used_mb / dev.total_mb) * 100) : 0;
    const div = document.createElement("div");
    div.className = "card";
    div.innerHTML = `
      <div class="card-hdr" style="margin-bottom:4px;">
        <span class="card-title">GPU ${dev.index}: ${esc(dev.name || "GPU")}</span>
        <span class="badge b-ai">${esc(dev.driver_model || "CUDA")}</span>
      </div>
      <div class="bar-bg"><div class="bar-fill" style="width:${pct.toFixed(1)}%"></div></div>
      <div class="kpi-row">
        <div class="mini-kpi"><div class="k">${esc(L.used)}</div><div class="v">${Math.round(dev.used_mb || 0)}M</div></div>
        <div class="mini-kpi"><div class="k">${esc(L.free)}</div><div class="v" style="color:var(--green)">${Math.round(dev.free_mb || 0)}M</div></div>
        <div class="mini-kpi"><div class="k">${esc(L.util)}</div><div class="v">${dev.utilization_pct ?? "-"}%</div></div>
        <div class="mini-kpi"><div class="k">${esc(L.temp)}</div><div class="v">${dev.temperature_c ?? "-"}C</div></div>
      </div>`;
    cards.appendChild(div);
  });
  renderProcessTable();
  const byGpu = data.history_by_gpu || {};
  drawSpark(byGpu[activeGpu] || data.history || [], activeTotalMb);
}
async function refreshStatus() {
  const L = I18N[CUR_LANG] || I18N.en;
  try {
    const res = await fetch(apiUrl("/api/status"), {headers: apiHeaders()});
    if (!res.ok) { setStatus(L.authErr + res.status, false); return; }
    const data = await res.json();
    setStatus(L.updated + new Date(data.timestamp * 1000).toLocaleTimeString(), true);
    renderDashboard(data);
  } catch (e) {
    setStatus(L.disconn + e, false);
  }
}
async function triggerClean(aggressive) {
  const L = I18N[CUR_LANG] || I18N.en;
  const res = await fetch(apiUrl("/api/clean"), {
    method: "POST", headers: apiHeaders(), body: JSON.stringify({aggressive})
  });
  const data = await res.json();
  setStatus(`${L.cleaned}${data.net_freed_mb || 0} MiB`, true);
  refreshStatus();
}
function pickModel(m) {
  document.getElementById("model-input").value = m;
  runCanCheck();
}
function copyCmd(btn, cmd) {
  const L = I18N[CUR_LANG] || I18N.en;
  if (navigator.clipboard) navigator.clipboard.writeText(cmd);
  btn.textContent = L.copied;
  setTimeout(() => { btn.textContent = L.copy; }, 1400);
}
async function runCanCheck() {
  const L = I18N[CUR_LANG] || I18N.en;
  const m = (document.getElementById("model-input").value || "").trim();
  const box = document.getElementById("can-result");
  if (!m) return;
  try {
    const sel = document.getElementById("gpu-select");
    const activeIdx = (sel && sel.value) ? sel.value : "0";
    let extra = `&device=${encodeURIComponent(activeIdx)}`;
    const curGpu = (LAST_DATA && Array.isArray(LAST_DATA.gpus)) ? LAST_DATA.gpus.find(g => String((g.device || {}).index ?? 0) === String(activeIdx)) : null;
    if (LAST_DATA && (!curGpu || !curGpu.device || Number(curGpu.device.total_mb || 0) <= 0)) {
      extra += "&vram_gb=12";
    }
    const res = await fetch(apiUrl(`/api/can?model=${encodeURIComponent(m)}&offline=1${extra}`), {headers: apiHeaders()});
    const data = await res.json();
    if (!res.ok) { box.innerHTML = `<div class="badge b-oom">${esc(data.error || "Error")}</div>`; return; }
    const pick = (data.scenarios || []).slice(0, 4).map(s => {
      const cls = s.status === "OK" ? "b-ok" : (s.status === "TIGHT" ? "b-tight" : "b-oom");
      return `<div class="scen"><div class="top"><span>${esc(s.quant)}</span><span class="badge ${cls}">${esc(s.status)}</span></div><div style="color:var(--muted);margin-top:4px;font-family:var(--mono);font-size:11px;">${s.total_gb.toFixed(1)} GB (${s.margin_gb>=0?'+':''}${s.margin_gb.toFixed(1)})</div></div>`;
    }).join("");
    const plan = data.primary_plan || {};
    const cmd = plan.command_str || "";
    const ctxLine = data.max_q4_context ? `<div style="font-size:12px;color:var(--muted);margin-bottom:8px;">${esc(L.maxCtx)}: <strong style="color:var(--text);font-family:var(--mono)">${Number(data.max_q4_context).toLocaleString()}</strong></div>` : "";
    box.innerHTML = `${ctxLine}<div class="scen-list">${pick}</div><div class="cmd-box"><code id="launch-cmd">${esc(cmd)}</code><button class="btn" style="padding:4px 9px;font-size:11px;" onclick="copyCmd(this, document.getElementById('launch-cmd').textContent)">${esc(L.copy)}</button></div>`;
  } catch (e) {
    box.innerHTML = `<div class="badge b-oom">${esc(e)}</div>`;
  }
}
applyI18n();
refreshStatus().then(() => runCanCheck());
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
    """Build a ThreadingHTTPServer + background multi-GPU telemetry collector without blocking."""
    lock = threading.Lock()
    history: collections.deque[dict[str, Any]] = collections.deque(maxlen=60)
    history_by_gpu: dict[str, collections.deque[dict[str, Any]]] = {}
    cached_scans: list[dict[str, Any]] = []
    stop_event = threading.Event()
    clean_lock = threading.Lock()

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
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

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

            if parsed.path == "/api/can":
                qs = urllib.parse.parse_qs(parsed.query)
                model_q = (qs.get("model") or [""])[0].strip()
                if not model_q:
                    self._send_json(400, {"error": "Missing query parameter: model"})
                    return
                offline = (qs.get("offline") or ["1"])[0] != "0"
                vram_raw = (qs.get("vram_gb") or [""])[0].strip()
                try:
                    dev_idx = int((qs.get("device") or ["0"])[0] or 0)
                    vram_gb = float(vram_raw) if vram_raw else None
                except ValueError:
                    self._send_json(400, {"error": "Invalid device or vram_gb parameter"})
                    return
                try:
                    cir = estimate_can_i_run(model_q, device_index=dev_idx, vram_gb=vram_gb, allow_network=not offline)
                    lp = build_launch_plan(model_q, device_index=dev_idx, vram_gb=vram_gb, allow_network=not offline, lang=lang)
                except ValueError as exc:
                    self._send_json(400, {"error": str(exc)})
                    return
                out = cir.to_dict()
                out["primary_plan"] = lp.primary_plan.to_dict() if lp.primary_plan else None
                self._send_json(200, out)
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
                with clean_lock:
                    rep = clean_vram(
                        dry_run=bool(body_data.get("dry_run", False)),
                        include_zombies=aggressive,
                        yes=aggressive,
                    )
                self._send_json(200, rep.to_dict())
                return

            self._send_json(404, {"error": "not_found"})

    class _CockpitHTTPServer(ThreadingHTTPServer):
        request_queue_size = 128
        daemon_threads = True

    httpd = _CockpitHTTPServer((host, port), CockpitHandler)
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
