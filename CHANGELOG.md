# Changelog

## v2.4.0 — 2026-12-14
- **2026 Model Catalog & Multimodal `config.json` Support**:
  - Added Qwen3 (`4B`, `8B`, `14B`, `32B`, `30B-A3B`), Gemma-3 (`4B`, `12B`, `27B`), DeepSeek-R1-0528-Qwen3-8B, DeepSeek-V3, and Wan2.1-14B presets + aliases in `estimator.py`, and updated `gpudoc serve` quick-select chips.
  - Added nested `text_config` extraction in `spec_from_hf_config` for multimodal HuggingFace configs (e.g., Gemma-3, Qwen-VL, Llama-4).
- **4 New PyTorch AST Fix Rules in `gpudoc fix`** (now 9 idempotent rules):
  - `GRAD_CKPT_USE_CACHE`: sets `model.config.use_cache = False` before `gradient_checkpointing_enable()`.
  - `EMPTY_CACHE_IN_LOOP`: removes per-step `torch.cuda.empty_cache()` calls inside loops.
  - `DATALOADER_PERSISTENT_WORKERS`: adds `persistent_workers=True` when `num_workers > 0`.
  - `DETACH_OUTPUT_APPEND`: rewrites live model output/logit/feature `.append(tensor)` calls to `.detach().cpu()`.
- **Web Cockpit Bugfix & Real Assets**:
  - Fixed a `ReferenceError` (`latestStatus` -> `LAST_DATA`) and initial fetch race condition in `gpudoc serve`'s built-in Instant Model Fit card.
  - Added real RTX 3060 12GB empirical accuracy benchmarks, real browser screenshots (`assets/web_cockpit.png`, `assets/trace_microscope.png`), and `.github/ISSUE_TEMPLATE/hardware_report.md`.

## v2.3.0 — 2026-12-13
- **Multi-Vendor GPU Adaptation**:
  - Added Linux AMD ROCm adapter (`rocm-smi --json` parser + `HIP_VISIBLE_DEVICES` / `ROCR_VISIBLE_DEVICES` index mapping).
  - Added Linux Intel Arc / Data Center GPU adapter (`xpu-smi discovery --json`).
  - Added native Windows WDDM non-NVIDIA adapter (Registry 64-bit `HardwareInformation.qwMemorySize` + PDH per-process Dedicated/Shared VRAM attribution) so AMD Radeon and Intel Arc GPUs work on Windows without extra drivers, while filtering out virtual display adapters.
  - Added non-NVML telemetry fallback in `watcher.py` so `watch`, `serve`, and `trace` stream live stats across AMD ROCm, Intel XPU, Apple Silicon, and Windows WDDM.
  - Added safe `torch.cuda.is_bf16_supported()` and TF32/ROCm guards in `benchmark.py` & `profiler.py` for older NVIDIA GPUs (Pascal GTX 10xx / Turing RTX 20xx) and PyTorch ROCm builds, plus lazy `torch` loading in `benchmark.py`.
  - Fixed a ~79s Windows startup stall in `watch`/`doctor` caused by `psutil.process_iter([])` fetching all process handles/env metadata instead of `psutil.process_iter()`.
- **100% Torch-Free & Headless CI Green Guarantee**:
  - Expanded GitHub Actions matrix to `ubuntu-latest`, `windows-latest`, and `macos-latest` across Python `3.10`, `3.11`, `3.12`, and `3.13`, plus `ruff` linting and wheel `sitecustomize.py` packaging verification.
  - Fixed all hardcoded local paths, unguarded CUDA/torch test imports, and added `?vram_gb=` fallback on `GET /api/can`.
- **Adapter & Stress Test Suites**:
  - Added `tests/test_gpu_adapters.py` and `tests/test_stress.py` (20-thread HTTP concurrency on `serve`, 50-file AST directory fixer idempotency, 10,000-point `trace` HTML benchmark, and full built-in LLM tier matrix).

## v2.2.0 — 2026-12-13
- **Precision OLED Web Cockpit & Microscope Overhaul**:
  - Redesigned `gpudoc serve` with a Precision OLED Hardware Telemetry UI (`tabular-nums`, Retina `<canvas>` oscilloscope, live process search filter, destructive-action confirmation, full `中文 / EN` toggle, and built-in **Model Fit & Launch Calculator** powered by new `GET /api/can`).
  - Redesigned `gpudoc trace` offline HTML microscope with high-DPI `<canvas>`, keyboard-accessible hotspots, and one-click `Copy Auto-Fix Command` CTA inside OOM alerts.
- **Project-Wide Auto-Fix (`gpudoc fix <dir>`)**:
  - `gpudoc fix` now accepts either a single `.py` file or an entire project directory (`.`), recursively auditing all Python files and skipping syntax-error files safely.
- **Zero-Traceback CLI Hardening & Lazy Startup**:
  - Fixed `watch --duration -1` infinite loop, `scan --device 99` PDH fallback leak, and raw Python tracebacks on invalid models/files/ports.
  - Lazy-loaded heavy modules in `cli.py` for noticeably snappier command startup.
- **Full Natural-Language Shell Coverage & Permanent Red-Team Suite**:
  - Fixed Chinese/English intent routing in `gpudoc` interactive shell for `fix`, `trace`, `shield`, `launch`, `serve`, `can`, and `run`.
  - Added permanent `tests/test_redteam.py` locking in all bad-input, directory-fix, and NLP regression cases.

## v2.1.0 — 2026-12-13
- **CLI Elegance & Composable `run`**:
  - Grouped `gpudoc --help` into 4 tidy categories (`Monitor & Inspect`, `Run, Debug & Auto-Fix`, `Models & Tuning`, `AI Agents`), added `--version`/`-V`, and hid legacy aliases (`can-i-run`, `boost`, `shell`, `version`).
  - Added `--trace`, `--trace-out`, `--shield`, `--panic-mb`, and `--webhook` directly to `gpudoc run`.
- **Faster Startup & Windows Polish**:
  - Merged Windows PDH `Dedicated` + `Shared` counters into a single query/collect pass in `scanner.py`.
  - Added 80ms TCP pre-check in `booster.py` before probing local Ollama HTTP API.
  - Added remote-desktop/streaming GPU process recognition (`GameViewerServer.exe`, ToDesk, Sunlogin, Parsec, RustDesk, Sunshine, Moonlight).
- **80-Column Adaptive Layouts & Multi-GPU Web Cockpit**:
  - Eliminated narrow-terminal table truncation across `scan`, `can`, `fix`, `launch`, and `ui` (compact bottom hotkey bar).
  - Made `launch` emit PowerShell-ready `$env:...` commands on Windows and localized notes.
  - Upgraded `gpudoc serve` with per-GPU `history_by_gpu` selector and live `中文 / EN` UI toggle.
- **Deeper `gpudoc fix` & `run -> fix` Loop**:
  - Added `DETACH_LOSS_AUGASSIGN` (`total_loss += loss`) and `EVAL_LOOP_NO_GRAD` (auto-wraps post-`model.eval()` loops inside mixed train+eval functions with `with torch.inference_mode():`).
  - `gpudoc run` OOM coroner now suggests the ready-to-run `gpudoc fix <file> --verify` command.
  - Added animated terminal showcase GIF (`assets/demo.gif`) and `ruff` lint config (`0` errors).

## v2.0.0 — 2026-12-13
- **Automated OOM Code Surgeon (`gpudoc fix`)**:
  - AST-based static diagnosis & surgical patching (`DETACH_LOSS_APPEND`, `ADD_NO_GRAD_EVAL`, `ZERO_GRAD_SET_TO_NONE`, `DATALOADER_PIN_MEMORY`) preserving user comments and formatting.
  - Supports unified diff preview, `--apply` with automatic `.bak` backup, `--output`, and live `--verify` Before-vs-After GPU verification.
- **Interactive VRAM Timeline Microscope (`gpudoc trace`)**:
  - Generates self-contained, zero-CDN dark HTML5 `<canvas>` reports (`gpudoc_trace.html`) with dual-axis VRAM/Shared-spill/Util charts, OOM crash markers, clickable Top-15 allocation hotspots, and embedded JSON export.
- **Overnight Anti-OOM Airbag & Alerts (`gpudoc shield`)**:
  - Automatically configures `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, triggers mid-run emergency VRAM reclaim on low headroom or WDDM spill, monitors thermal thresholds, writes crash dump JSONs, and sends alerts to Feishu/Lark, DingTalk, WeCom, Discord, Slack, or generic webhooks.
- **One-Click Optimal LLM Launcher (`gpudoc launch`)**:
  - Calculates safe quantization, context length, Flash Attention / KV quantization flags, and full or proportional partial GPU layer offload (`-ngl`) across `ollama`, `llama-server`, and `vllm`, with optional `--boost` and `--exec`.
- **Zero-Dependency Multi-GPU Web Cockpit (`gpudoc serve`)**:
  - `ThreadingHTTPServer` web dashboard + REST telemetry API (`/`, `/api/health`, `/api/status`, `POST /api/clean`) with 60-sample ring buffer and optional `--token` authentication.
- **Expanded Agent Integration**:
  - Added `/fix`, `/trace`, `/shield`, `/launch`, `/serve` to interactive `gpudoc` shell and `gpudoc_fix_preview` + `gpudoc_launch_plan` tools to native stdio MCP server.

## v1.0.0 — 2026-12-13
- **Rebranded to `gpudoc`**: Clean, memorable CLI & PyPI package name (`gpudoc`).
- **Cross-Platform Hardening**:
  - Added `CUDA_VISIBLE_DEVICES` logical-to-physical index mapping for shared Linux servers.
  - Added Apple Silicon Unified Memory detection on macOS and clean CPU-only fallbacks.
  - Confirmed core commands (`scan`, `can`, `mcp`, `ui`) run cleanly without `torch` installed.
- **Improved OOM Post-Mortem Coroner**:
  - Prioritizes `MISSING_NO_GRAD` diagnosis in validation/evaluation loops (`examples/missing_nograd_oom_demo.py`).
- **Open-Source Release Infrastructure**:
  - Added GitHub Actions CI (`ubuntu-latest` & `windows-latest`, Python 3.10–3.12), PyPI OIDC release workflow, Issue/PR templates, `CONTRIBUTING.md`, and bilingual `README.md` / `README_zh.md`.

## v0.3.1 — 2026-12-13
- Added Agent-style interactive slash/natural-language shell (`gpudoc`).
- Sped up `fit` batch search ~3x with single-step probing and FP32 hint carry-forward.
- Auto-resolved `.py` scripts in `run` / `boost` using `sys.executable`.
- Added ±2-line source context to OOM Post-Mortem Coroner and single-line TUI process rows.

## v0.3.0 — 2026-12-13
- Added zero-invasion `run` OOM Post-Mortem Coroner, `clean` / `boost`, zero-download `can-i-run`, zero-dependency stdio `mcp` server, full-screen `ui` cockpit, and `--export` dark SVG report cards.

## v0.2.0 — 2026-12-13
- Added automatic `zh`/`en` bilingual UI, live animated `watch` dashboard, grouped `scan`, TL;DR summary cards, and `doctor`.

## v0.1.0 — 2026-12-13
- Initial prototype with Windows PDH per-process VRAM attribution, empirical Roofline `bench`, and WDDM spill-safe `fit`.
