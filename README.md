# vramdoc v0.3

**Built for Humans & AI Agents (Native MCP Server | Bilingual 中文 / English).**

The all-in-one GPU & VRAM Doctor for 8GB–16GB PyTorch users, local LLM builders, and shared Linux GPU servers.

---

## What `vramdoc` Does (v0.3 Power Suite)

1. **`vramdoc` / `vramdoc scan`** — Exposes real per-app Dedicated & Shared VRAM on Windows (solving `nvidia-smi` `N/A`) and multi-GPU Linux servers (`--all --cmd`), groups duplicate browser processes, and flags `ZOMBIE?` compute holders.
2. **`vramdoc run <cmd>` — Zero-Invasion OOM Post-Mortem Coroner** — Wrap any training command without editing a single line of code. If PyTorch OOMs, `vramdoc` captures live allocator snapshots before teardown and pinpoints the exact `file.py:line` causing `REPEATED_GRAPH_LEAK` (`losses.append(loss)`), `MISSING_NO_GRAD`, or `SINGLE_HUGE_ALLOC`.
3. **`vramdoc clean` & `vramdoc boost -- <cmd>`** — Gracefully unloads Ollama models (`keep_alive: 0`) and pauses Wallpaper Engine (`-control pause`), then **automatically resumes your wallpaper** when training exits.
4. **`vramdoc can-i-run <model>` — Zero-Download VRAM Estimator** — Resolves local/HuggingFace `config.json` (~2 KB) or built-in specs in <1s to tell you if FP16, INT8, Q4, LoRA, QLoRA, or Full Fine-Tune fits on your GPU + computes your max safe Q4 context length.
5. **`vramdoc fit`** — Dissects PyTorch VRAM into weights/grads/optimizer/activations/cache, finds WDDM spill-safe max batch sizes via binary search, gives a 3-second TL;DR verdict, and exports dark geek SVG report cards (`--export card.svg`).
6. **`vramdoc watch` & `vramdoc ui`** — Live animated GPU/CPU dashboard (`--duration 0` continuous mode) + full-screen `btop`-style cockpit TUI (`[↑/↓]` select, `[u]` unload Ollama, `[p]` pause wallpaper, `[x]` kill, `[l]` zh/en).
7. **`vramdoc mcp` — Native AI Coding Agent Eye** — Zero-dependency stdio MCP Server (`vramdoc mcp --print-config`) for Cursor, Claude Code, and Antigravity.

---

## Quick Installation

```bash
git clone https://github.com/<your-username>/vramdoc.git
cd vramdoc
pip install -e . --no-build-isolation --no-deps
```

---

## Verified Showcase on RTX 3060 12GB

### 1. Zero-Invasion OOM Post-Mortem (`vramdoc run python examples/leaky_oom_demo.py`)
Catches the exact culprit line and block count when an autograd graph leak crashes training:
```text
OOM 显存验尸官 — 案发现场精准定位
疑似计算图持续泄漏（同一行代码反复累积张量/未调 .item()）
  1. examples/leaky_oom_demo.py:21 in train_with_leak()  (2136.1 MiB, 134 blocks)
      > out = model(x)
怎么解决：检查是否在列表/日志中直接保存了带梯度的 loss 张量，改用 `loss.item()` 或 `.detach()`。
```

### 2. Zero-Download Estimator (`vramdoc can-i-run qwen2.5-7b --export assets/can_i_run_qwen7b.svg`)
![Can I Run Qwen2.5-7B](assets/can_i_run_qwen7b.svg)

### 3. PyTorch Auto-Tuner (`vramdoc fit --preset resnet50 --max-batch 128 --export assets/fit_resnet50.svg`)
![Fit ResNet50](assets/fit_resnet50.svg)

### 4. Give Your AI Coding Agent GPU Vision (`vramdoc mcp --print-config`)
Paste the JSON output from `vramdoc mcp --print-config` into Cursor, Claude Code, or Antigravity so your agent can call `vramdoc_scan`, `vramdoc_watch`, `vramdoc_can_i_run`, `vramdoc_bench`, and `vramdoc_fit` directly.

---

## CLI Reference

```bash
vramdoc                                        # Instant grouped VRAM scan (auto zh/en)
vramdoc scan --all --cmd                       # Multi-GPU server scan + cleanest GPU pick
vramdoc doctor                                 # Scan + 3s live GPU telemetry checkup
vramdoc watch --duration 0                     # Live animated monitor (Ctrl+C to summarize)
vramdoc ui                                     # Full-screen interactive GPU cockpit TUI
vramdoc clean --dry-run                        # Preview safe Ollama/Wallpaper reclamation
vramdoc boost -- python train.py --epochs 10   # Clear VRAM, watch/coroner run, restore on exit
vramdoc run python train.py                    # Zero-invasion OOM coroner & telemetry
vramdoc can-i-run Qwen/Qwen2.5-7B-Instruct     # 0-download feasibility & max Q4 context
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
