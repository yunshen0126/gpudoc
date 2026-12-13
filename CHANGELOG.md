# Changelog

## v1.0.0 — 2026-12-14
Initial public release of `gpudoc`:

- **Multi-OS & Multi-Vendor VRAM Telemetry (`scan` / `watch` / `doctor` / `ui`)**:
  - Real per-process Dedicated & Shared GPU VRAM attribution on Windows via PDH counters (eliminating `nvidia-smi` `N/A`), with WDDM virtual-commit capping and remote-desktop/animated-wallpaper detection.
  - Multi-GPU Linux server support via NVML (`CUDA_VISIBLE_DEVICES`), AMD ROCm (`rocm-smi` / `HIP_VISIBLE_DEVICES`), Intel Arc/XPU (`xpu-smi`), native Windows Registry + PDH fallback for non-NVIDIA GPUs, Apple Silicon Unified Memory, and CPU-only mode.
  - Fast live bottleneck/leak/thermal-throttle detector (`watch` / `doctor`) and interactive full-screen cockpit (`gpudoc ui`).
- **Zero-Invasion OOM Coroner, AST Auto-Fixer & Timeline Microscope (`run` / `fix` / `trace` / `shield`)**:
  - Pinpoints the exact `file.py:line` holding top GPU allocations at `CUDA out of memory` time (`gpudoc run`).
  - 9-rule strictly idempotent PyTorch AST auto-fixer (`gpudoc fix` on single files or whole directories) with diff preview, automatic `.bak` backup, and live Before-vs-After GPU `--verify`.
  - Single-file offline HTML5 `<canvas>` VRAM timeline (`gpudoc run --trace`) and mid-run low-VRAM airbag + webhook alerts (`gpudoc run --shield`).
- **Zero-Download LLM Sizing & Launcher (`can` / `launch`)**:
  - Built-in presets (including Qwen3, Qwen2.5, Gemma-3, DeepSeek-R1/V3, Llama-3.x, FLUX.1, Wan2.1) and ~2 KB HuggingFace `config.json` resolution (including nested multimodal `text_config`).
  - Ready-to-run Ollama, `llama-server` (`-ngl` layer offload), and vLLM commands across FP16 / INT8 / Q4 / LoRA / QLoRA.
- **Hardware Roofline Benchmark, Batch Auto-Tuner, Web Cockpit & MCP (`bench` / `fit` / `serve` / `mcp`)**:
  - Empirical GEMM TFLOPS, VRAM bandwidth, PCIe H2D speed, and automatic safe batch search (`FP32`, `AMP FP16`, `AMP BF16`, `GradCkpt`) with older-GPU/ROCm safe guards.
  - Zero-dependency OLED multi-GPU Web Cockpit + REST API (`gpudoc serve`), 7-tool native stdio MCP server (`gpudoc mcp`), full English / 中文 UI, and Python 3.10–3.13 CI across Linux, Windows, and macOS.
