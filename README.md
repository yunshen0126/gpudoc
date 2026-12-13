# vramdoc v0.3.1

**Built for Humans & AI Agents (Native MCP Server | Agent-Style Interactive Shell | 中文 / English).**

The all-in-one GPU & VRAM Doctor for 8GB–16GB PyTorch users, local LLM builders, and shared Linux GPU servers.

---

## What Makes `vramdoc` Feel Effortless

- **Agent-Style Interactive Console (`vramdoc`)**: Launch an interactive terminal prompt (`vramdoc › `) supporting both slash commands (`/scan`, `/ui`, `/can qwen2.5-7b`, `/fit resnet50`, `/run train.py`, `/clean`) and plain Chinese/English queries (`谁占了显存`, `能跑 qwen2.5-7b 吗`, `清场`).
- **Auto-Resolve `.py` Scripts**: Just type `vramdoc run train.py` or `vramdoc boost train.py` — no need to spell out long `python.exe` paths.
- **Zero-Invasion OOM Post-Mortem Coroner**: Captures live PyTorch allocator snapshots right before crash teardown and prints the culprit `file.py:line` with ±2 lines of source context (`REPEATED_GRAPH_LEAK`, `MISSING_NO_GRAD`, `SINGLE_HUGE_ALLOC`).
- **3x Faster `fit` + WDDM Spill Guard**: Probes batch boundaries in single-step fast mode, carries `fp32` safe bounds forward into `AMP` checks, and blocks silent Windows Shared RAM overflows.
- **Full Bilingual UI (`zh` / `en`)**: Auto-detects Chinese Windows/locales (switch anytime with `--lang zh` / `--lang en` or `/lang`).

---

## Quick Installation

```bash
git clone https://github.com/<your-username>/vramdoc.git
cd vramdoc
pip install -e . --no-build-isolation --no-deps
```

> **Tip for PowerShell users**: Add `Set-Alias vramdoc "<your-python-env>\Scripts\vramdoc.exe"` to your `$PROFILE` so typing `vramdoc` anywhere wakes the interactive console!

---

## Verified Showcase on RTX 3060 12GB

### 1. Zero-Invasion OOM Post-Mortem (`vramdoc run examples/leaky_oom_demo.py`)
```text
OOM 显存验尸官 — 案发现场精准定位
疑似计算图持续泄漏（同一行代码反复累积张量/未调 .item()）

主要涉案代码位置（按崩溃瞬间活跃显存排序）：
  1. examples/leaky_oom_demo.py:21 in train_with_leak()  (2136.1 MiB, 134 blocks)
          20 |     for step in range(200):
      >   21 |         out = model(x)
          22 |         loss = (out ** 2).mean()
          23 |         # BUG: forgetting .item() retains the entire autograd graph in VRAM every step!
          24 |         loss_history.append(loss)
```

### 2. Zero-Download Estimator (`vramdoc can qwen2.5-7b --export assets/can_i_run_qwen7b.svg`)
![Can I Run Qwen2.5-7B](assets/can_i_run_qwen7b.svg)

### 3. PyTorch Auto-Tuner (`vramdoc fit --preset resnet50 --max-batch 128 --export assets/fit_resnet50.svg`)
![Fit ResNet50](assets/fit_resnet50.svg)

### 4. Give Your AI Coding Agent GPU Vision (`vramdoc mcp --print-config`)
Paste the JSON output from `vramdoc mcp --print-config` into Cursor, Claude Code, or Antigravity so your agent can call `vramdoc_scan`, `vramdoc_watch`, `vramdoc_can_i_run`, `vramdoc_bench`, and `vramdoc_fit` directly.

---

## CLI Reference

```bash
vramdoc                                        # Launch Agent-style interactive console (--oneshot for quick scan)
vramdoc scan [--all --cmd]                     # Grouped VRAM attribution (multi-GPU server zombie detector)
vramdoc doctor                                 # Scan + 3s live GPU telemetry checkup
vramdoc watch [--duration 0]                   # Live animated monitor (0 = continuous until Ctrl+C)
vramdoc ui                                     # Full-screen interactive GPU cockpit TUI
vramdoc clean [--dry-run]                      # Gracefully unload Ollama & pause Wallpaper Engine
vramdoc boost train.py --epochs 10             # Clear VRAM, run with OOM coroner, restore wallpaper on exit
vramdoc run train.py                           # Zero-invasion OOM coroner & telemetry
vramdoc can Qwen/Qwen2.5-7B-Instruct           # Short alias for `can-i-run` (0-download feasibility)
vramdoc bench --quick --export bench.svg       # Empirical GEMM TFLOPS, VRAM & PCIe BW
vramdoc fit --preset gpt2_small --export g.svg # PyTorch VRAM anatomy & batch auto-tuner
vramdoc mcp --print-config                     # Print MCP server config for AI Agents
```

## Running Tests

```bash
pytest tests -v
```

## License

MIT
