# gpudoc

<div align="center">

**The GPU & VRAM Doctor for Humans & AI Coding Agents.**

[![Python 3.10-3.13](https://img.shields.io/badge/python-3.10--3.13-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![MCP Native](https://img.shields.io/badge/MCP-Native%20Server-purple.svg)](#-give-your-ai-coding-agent-gpu-vision-gpudoc-mcp)
[![Bilingual](https://img.shields.io/badge/i18n-English%20%7C%20%E4%B8%AD%E6%96%87-cyan.svg)](README_zh.md)

[English](README.md) | [简体中文](README_zh.md)

<br /><br />

![gpudoc Demo](assets/demo.gif)

</div>

---

Stop guessing PyTorch batch sizes, hunting invisible Windows `nvidia-smi` `N/A` VRAM consumers, or staring at generic `CUDA out of memory` tracebacks.

`gpudoc` is a lightweight, zero-bloat CLI + interactive shell + native MCP server that **diagnoses, catches OOM code lines, reclaims VRAM safely, and auto-tunes training** on 8GB–16GB GPUs, Apple Silicon Macs, and multi-GPU Linux servers.

## Why `gpudoc`? (vs. `nvidia-smi`, `gpustat`, `nvitop`)

| Capability | `nvidia-smi` | `gpustat` / `nvitop` | **`gpudoc`** |
| :--- | :---: | :---: | :---: |
| Windows per-process VRAM (no `N/A`) | ❌ | Partial | ✅ Native PDH Dedicated & Shared |
| Silent Windows WDDM RAM-spill guard | ❌ | ❌ | ✅ Blocks sluggish system-RAM overflow |
| Zero-invasion **OOM line-number coroner & AST auto-fixer** | ❌ | ❌ | ✅ Pinpoints & patches files or whole `src/` (`run` / `fix`) |
| Interactive offline VRAM timeline microscope (`trace`) | ❌ | ❌ | ✅ Single-file HTML5 `<canvas>` + Top-15 hotspots |
| Overnight anti-OOM airbag & webhook alerts (`shield`) | ❌ | ❌ | ✅ Mid-run reclaim + Feishu/DingTalk/Discord/Slack |
| Graceful VRAM cleaner (`Ollama` + `Wallpaper`) | ❌ | ❌ | ✅ Pauses & auto-restores on exit |
| Zero-download LLM estimator & launcher (`can` / `launch`) | ❌ | ❌ | ✅ Auto-tunes Ollama / llama-server / vLLM |
| Zero-dependency multi-GPU Web Cockpit (`serve`) | ❌ | ❌ | ✅ OLED oscilloscope + model fit calc + `--token` auth |
| PyTorch VRAM anatomy & batch auto-tuner (`fit`) | ❌ | ❌ | ✅ FP32 / AMP / GradCkpt + TL;DR |
| Native stdio **MCP Server** for AI Agents | ❌ | ❌ | ✅ 7 tools for Cursor / Claude Code / Antigravity |
| Full bilingual UI (`English` / `中文`) | ❌ | ❌ | ✅ Auto-detects OS locale |

---

## Hardware & OS Compatibility

Tested on **Python 3.10 – 3.13** across **Windows 10/11, Linux, and macOS**:

| Hardware / Platform | Telemetry & Radar (`scan` / `watch` / `ui` / `serve` / `can` / `launch`) | AST Fixer (`fix`) | PyTorch Profiling (`bench` / `fit` / OOM Coroner) |
| :--- | :---: | :---: | :---: |
| **NVIDIA (GTX 10/16, RTX 20/30/40/50, A100/H100/T4/L40S)** | ✅ NVML + `nvidia-smi` + Win PDH | ✅ | ✅ CUDA (`fit` skips BF16 on Pascal/Turing safely) |
| **AMD Radeon / Instinct (Linux ROCm)** | ✅ `rocm-smi --json` + `HIP_VISIBLE_DEVICES` | ✅ | ✅ PyTorch ROCm (`torch.version.hip`) |
| **AMD Radeon / Intel Arc (Windows WDDM)** | ✅ Native Registry VRAM + Win PDH per-process | ✅ | Requires CUDA or ZLUDA/DirectML-to-CUDA bridge |
| **Intel Arc / Data Center GPU (Linux)** | ✅ `xpu-smi discovery --json` | ✅ | Requires PyTorch CUDA/ROCm backend for `fit`/`bench` |
| **Apple Silicon (M1 / M2 / M3 / M4 macOS)** | ✅ Unified Memory (~75% GPU budget) | ✅ | CPU/Metal `can`/`launch`/`fix`; CUDA profiler not applicable |
| **CPU-only / Headless CI** | ✅ `can --vram-gb`, `launch --vram-gb`, `mcp`, `serve` | ✅ | Cleanly skipped without `torch` |

---

## Quick Start

```bash
pip install gpudoc
# Or install directly from source:
pip install -e ".[dev]" --no-build-isolation
```

Run `gpudoc` in any terminal to launch the **Agent-style interactive console** (`gpudoc › `), or invoke commands directly:

```bash
gpudoc --oneshot               # Instant grouped VRAM scan (no torch needed, <0.8s)
gpudoc scan --all --cmd        # Multi-GPU Linux server scan + zombie detection + cleanest GPU
gpudoc ui                      # Full-screen interactive GPU cockpit TUI
gpudoc serve --port 8765       # OLED multi-GPU Web Cockpit + built-in model fit calculator
gpudoc watch --duration 0      # Live animated bottleneck/leak/throttle monitor
gpudoc doctor                  # Scan + 3s live GPU telemetry checkup
gpudoc clean --dry-run         # Preview safe Ollama unload & Wallpaper Engine pause
gpudoc run --boost train.py    # Clear VRAM, watch/coroner run, restore wallpaper on exit
gpudoc run --trace train.py    # Export offline interactive HTML VRAM timeline & hotspot microscope
gpudoc run --shield train.py   # Overnight anti-OOM airbag + crash dump + webhook notifications
gpudoc fix src/                # Recursively audit & patch an entire PyTorch project directory
gpudoc fix train.py --verify   # AST auto-surgeon with diff & Before/After GPU verification
gpudoc can qwen2.5-7b          # 0-download feasibility & max safe Q4 context length
gpudoc launch qwen2.5-7b       # Auto-tune Ollama / llama-server / vLLM flags (+ --exec)
gpudoc bench --quick           # Empirical GEMM TFLOPS, VRAM BW, PCIe H2D & Ridge Points
gpudoc fit --preset resnet50   # PyTorch VRAM breakdown & safe batch auto-tuner
gpudoc mcp --print-config      # Print MCP config for Cursor / Claude Code / Antigravity
```

---

## Real Verified Showcase (RTX 3060 12GB)

### 1. Zero-Invasion OOM Post-Mortem Coroner (`gpudoc run examples/leaky_oom_demo.py`)
No code edits required. Pass any `.py` script directly and `gpudoc` pinpoints the leaking or un-guarded `torch.no_grad()` line:
```text
OOM Post-Mortem Coroner — Crash Root Cause
Autograd graph / tensor leak detected (repeatedly accumulating tensors at one line)

Top active GPU allocations at crash moment:
  1. examples/leaky_oom_demo.py:21 in train_with_leak()  (2136.1 MiB, 134 blocks)
          20 |     for step in range(200):
      >   21 |         out = model(x)
          22 |         loss = (out ** 2).mean()
          23 |         # BUG: forgetting .item() retains the entire autograd graph in VRAM every step!
          24 |         loss_history.append(loss)
```
Also catches validation loops missing `with torch.no_grad():` (`examples/missing_nograd_oom_demo.py` -> `MISSING_NO_GRAD`).

### 2. Zero-Download Model Estimator (`gpudoc can qwen2.5-7b --export assets/can_i_run_qwen7b.svg`)
![Can I Run Qwen2.5-7B](assets/can_i_run_qwen7b.svg)

### 3. PyTorch Batch & Speed Auto-Tuner (`gpudoc fit --preset resnet50 --max-batch 128 --export assets/fit_resnet50.svg`)
![Fit ResNet50](assets/fit_resnet50.svg)

### 4. Interactive VRAM Microscope (`gpudoc trace examples/leaky_oom_demo.py --out assets/trace_demo.html`)
Exports a standalone dark HTML timeline ([`assets/trace_demo.html`](assets/trace_demo.html)) with VRAM/GPU utilization plots, OOM crash markers, and clickable Top-15 allocation hotspots.

### 5. Give Your AI Coding Agent GPU Vision (`gpudoc mcp`)
Run `gpudoc mcp --print-config` and paste the JSON into Cursor, Claude Code, or Antigravity to expose `gpudoc_scan`, `gpudoc_watch`, `gpudoc_can_i_run`, `gpudoc_bench`, `gpudoc_fit`, `gpudoc_fix_preview`, and `gpudoc_launch_plan` directly to your AI assistant.

---

## Python API (2-Line Integration)

```python
import torch, torch.nn as nn, torch.nn.functional as F
import gpudoc

report = gpudoc.diagnose(
    lambda: nn.Sequential(nn.Linear(1024, 2048), nn.GELU(), nn.Linear(2048, 10)),
    input_fn=lambda bs, dev: (torch.randn(bs, 1024, device=dev), torch.randint(0, 10, (bs,), device=dev)),
    loss_fn=F.cross_entropy,
    name="MyMLP",
)
print(report.recommended_recipe, "grad_accum=", report.recommended_grad_accum)
```

## License

MIT
