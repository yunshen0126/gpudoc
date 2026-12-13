# Contributing to gpudoc

Thank you for helping make GPU diagnostics painless!

## Local Development Setup

```bash
git clone https://github.com/TianZhongyu/gpudoc.git
cd gpudoc
pip install -e ".[dev]" --no-build-isolation
pytest tests -v
```

Note: GPU/CUDA tests in `tests/test_profiler.py` and `tests/test_runner.py` automatically skip on CPU-only machines.

## Key Engineering Rules

1. **Keep core CLI fast (<1s)**: Never import `torch` at module import time in `cli.py`, `scanner.py`, `watcher.py`, `estimator.py`, `booster.py`, `mcp_server.py`, or `shell.py`.
2. **Bilingual parity**: Whenever you add or rename a string key in `src/gpudoc/i18n.py`, add it to both `"zh"` and `"en"` (`tests/test_i18n.py` enforces exact key parity).
3. **Graceful cross-platform degradation**: `scan`, `can`, and `mcp` must never crash when `pynvml`, `nvidia-smi`, or `torch` are absent.
