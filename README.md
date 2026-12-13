# gpudoc

VRAM diagnostics, PyTorch OOM line-number tracing, AST auto-fixing, and LLM/batch sizing for local GPUs (4GB–32GB) and multi-GPU servers (48GB–192GB+).

[![CI](https://github.com/yunshen0126/gpudoc/actions/workflows/ci.yml/badge.svg)](https://github.com/yunshen0126/gpudoc/actions/workflows/ci.yml)
[![Python 3.10-3.13](https://img.shields.io/badge/python-3.10--3.13-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[English](README.md) | [简体中文](README_zh.md)

![gpudoc demo](assets/demo.gif)

I built `gpudoc` on an RTX 3060 12GB after getting tired of three things: Windows `nvidia-smi` printing `N/A` for every process, PyTorch `CUDA out of memory` tracebacks pointing inside `torch.nn` instead of the line retaining the autograd graph, and guessing whether a 7B/14B/32B model or training batch will fit before downloading or crashing.

## What it does

- **Per-process VRAM on Windows and Linux**: reads Windows PDH counters directly (so `N/A` becomes real PID numbers, plus WDDM shared-RAM spill) and flags idle/zombie processes holding VRAM on shared Linux servers.
- **OOM line-number coroner & 9-rule AST fixer**: runs any `.py` script with zero code edits (`gpudoc run`), pinpoints the line holding tensors at crash time, and patches common PyTorch leaks (`loss` without `.item()`, live output tensors without `.detach().cpu()`, eval loops missing `inference_mode()`, `use_cache` + gradient checkpointing conflicts, `empty_cache()` in loops, `DataLoader` `pin_memory`/`persistent_workers`) with `--verify`.
- **Zero-download LLM sizing & launcher**: reads local presets (including Qwen3, Gemma-3, DeepSeek-R1/V3, Llama-3.x, FLUX.1, Wan2.1) or HuggingFace `config.json` (~2 KB, including nested multimodal `text_config`) to estimate FP16 / INT8 / Q4 / LoRA / QLoRA footprints and emit Ollama, `llama-server`, and vLLM commands (`gpudoc can`, `gpudoc launch`).
- **Live telemetry & crash capture**: terminal dashboard (`gpudoc ui`), local multi-GPU web cockpit (`gpudoc serve`), standalone HTML VRAM timeline (`gpudoc run --trace`), and low-VRAM rescue + webhook alerts (`gpudoc run --shield`).
- **MCP server**: exposes 7 stdio tools (`gpudoc mcp`) for Cursor, Claude Code, and Antigravity.

## Install

```bash
pip install git+https://github.com/yunshen0126/gpudoc.git
```

Or clone and install in editable mode:

```bash
git clone https://github.com/yunshen0126/gpudoc.git
cd gpudoc
pip install -e ".[dev]"
```

Core commands (`scan`, `watch`, `ui`, `serve`, `can`, `launch`, `fix`, `mcp`) run without `torch` installed. PyTorch is only needed for `bench`, `fit`, and PyTorch OOM stack tracing.

## Usage

Run `gpudoc` with no arguments to open an interactive shell (`gpudoc › `), or call subcommands directly:

```bash
gpudoc --oneshot               # Per-process VRAM breakdown and reclaimable desktop apps
gpudoc scan --all --cmd        # Scan all GPUs on a server and pick the cleanest index
gpudoc watch --duration 0      # Live GPU util, clocks, temp, and CPU contention monitor
gpudoc ui                      # Full-screen terminal dashboard
gpudoc serve --port 8765       # Multi-GPU local web cockpit + REST API
gpudoc run train.py            # Run script with OOM line-number coroner attached
gpudoc run --trace train.py    # Export standalone HTML VRAM timeline + hotspots
gpudoc fix src/                # Audit a file or directory for OOM bugs (preview diff first)
gpudoc fix train.py --verify   # Patch file (with .bak backup) and verify before vs after on GPU
gpudoc can qwen3-8b            # Estimate LLM inference/fine-tuning VRAM without downloading weights
gpudoc launch qwen3-8b         # Generate Ollama / llama-server / vLLM flags for current free VRAM
gpudoc bench --quick           # Measure real GEMM TFLOPS, VRAM bandwidth, and PCIe H2D speed
gpudoc fit --preset resnet50   # Binary-search max safe batch size across FP32 / FP16 / BF16 / Ckpt
```

## Real Screenshots & RTX 3060 12GB Measurements

### 1. Live Multi-GPU Web Cockpit (`gpudoc serve`)
![gpudoc Web Cockpit](assets/web_cockpit.png)

### 2. Zero-Invasion OOM Coroner & Timeline Microscope (`gpudoc run --trace examples/leaky_oom_demo.py`)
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
![gpudoc Trace Microscope](assets/trace_microscope.png)

Running `gpudoc fix examples/leaky_oom_demo.py --verify` patches line 24 to `loss_history.append(loss.item())` and confirms the crash disappears (`3414 MiB OOM -> 1398 MiB OK`). Offline HTML sample: [`assets/trace_demo.html`](assets/trace_demo.html).

### 3. Measured vs Estimated Accuracy (RTX 3060 12GB, Windows 11, PyTorch 2.5.1)

| Workload | Measured CUDA Reserved | `gpudoc` Output | Difference & Reason |
| :--- | :---: | :---: | :--- |
| **GPT-2-Small FP16** (`0.124B`, seq `1024`) | `0.29 GB` (weights + KV) | `0.98 GB` (`can`) | `+0.69 GB` fixed CUDA context + runtime headroom |
| **Qwen2.5-1.5B FP16** (`1.54B`, seq `2048`) | `2.95 GB` (weights + KV) | `3.86 GB` (`can`) | `+0.91 GB` runtime buffer (avoids borderline OOMs) |
| **Qwen2.5-3B FP16** (`3.09B`, seq `2048`) | `5.85 GB` (weights + KV) | `6.98 GB` (`can`) | `+1.13 GB` runtime + activation scratch margin |
| **ResNet50 Train** (`batch=64`, FP32 -> AMP FP16) | `6390 MiB` -> `3322 MiB` | `188.5/s` -> `343.8/s` | Live `gpudoc fit` measurement (`1.82x` faster, `-48%` VRAM) |

![Can I Run Qwen2.5-7B](assets/can_i_run_qwen7b.svg)
![Fit ResNet50](assets/fit_resnet50.svg)

## Hardware support & caveats

Tested across **Python 3.10 – 3.13** on Windows, Linux, and macOS:

| Hardware / OS | Telemetry (`scan` / `watch` / `can` / `launch`) | AST Fixer (`fix`) | PyTorch Profiling (`bench` / `fit` / OOM tracer) |
| :--- | :--- | :---: | :--- |
| **NVIDIA (GTX 10/16, RTX 20–50, T4/A100/H100)** | NVML + `nvidia-smi` + Win PDH | Yes | Full CUDA support (auto-skips BF16/TF32 on older cards) |
| **AMD Radeon / Instinct (Linux ROCm)** | `rocm-smi --json` + `HIP_VISIBLE_DEVICES` | Yes | Compatible with PyTorch ROCm builds (`torch.version.hip`) |
| **AMD Radeon / Intel Arc (Windows)** | Native Registry VRAM + Win PDH | Yes | Native Windows display drivers lack CUDA; needs CUDA backend |
| **Intel Arc / Data Center GPU (Linux)** | `xpu-smi discovery --json` | Yes | Telemetry & sizing only unless PyTorch CUDA backend is used |
| **Apple Silicon (M1–M4 macOS)** | Unified Memory (~75% GPU budget) | Yes | Sizing, launcher & AST fixes work; CUDA profiler n/a |
| **CPU-only / CI** | Works with `--vram-gb` | Yes | Skips cleanly without `torch` |

Notes and safety boundaries:
- **No driver, BIOS, or kernel modifications**: `gpudoc` is strictly user-space. Unlike kernel-level overclock/unlock patches, it does not modify firmware, VBIOS, or GPU drivers.
- **Read-only by default**: `scan`, `watch`, `can`, `launch`, and `fix <path>` never kill processes or edit files unless you pass `--apply` (which writes a `.bak` copy first) or run `clean` / `--boost` without `--dry-run`.
- **Hardware testing**: NVIDIA Windows 11 (RTX 3060 12GB) and headless CI across Linux/Windows/macOS are verified end-to-end; AMD ROCm, Intel XPU, and Apple Silicon telemetry parsers pass unit tests with mocked device outputs—real hardware reports are welcome via the [Hardware Report template](.github/ISSUE_TEMPLATE/hardware_report.md).

## MCP integration

Print the stdio config for Cursor, Claude Code, or Antigravity:

```bash
gpudoc mcp --print-config
```

Exposes 7 tools: `gpudoc_scan`, `gpudoc_watch`, `gpudoc_can_i_run`, `gpudoc_bench`, `gpudoc_fit`, `gpudoc_fix_preview`, and `gpudoc_launch_plan`.

## License

MIT — see [LICENSE](LICENSE).
