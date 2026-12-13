# Changelog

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
