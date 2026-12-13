# vramdoc

**VRAM Doctor for 8GB–16GB PyTorch Users & Shared GPU Servers (Bilingual: 中文 / English).**

Stop guessing batch sizes, hunting invisible Windows `nvidia-smi` `N/A` VRAM consumers, or debugging slow/leaking training runs blind. `vramdoc` auto-detects your OS language (or switches via `--lang zh` / `--lang en`), exposes real per-app VRAM usage, runs a live animated GPU/CPU monitor, finds exact physical VRAM batch boundaries before Windows WDDM silently spills to system RAM, and outputs clean TL;DR prescriptions + structured `--json` telemetry for AI coding agents.

---

## What's New in v0.2.0

- **Auto Bilingual UI (`zh` / `en`)**: Automatically speaks Chinese on Chinese Windows/locales and English otherwise (override anytime with `--lang zh` or `--lang en`).
- **Real-Time Live `watch` Dashboard**: Animated terminal progress bars, GPU utilization sparklines (`▁▂▃▄▅▆▇█`), default 5s quick check, plus continuous `--duration 0` mode (`Ctrl+C` to stop and summarize).
- **Decluttered `scan` & Zero-Arg Entry**: Bare `vramdoc` runs an instant grouped VRAM checkup (`msedge.exe (x2)`); `--raw` restores per-PID rows, `--all --cmd` scans multi-GPU servers and flags `ZOMBIE?` compute holders.
- **All-in-One `vramdoc doctor`**: Instant VRAM scan + 3-second live bottleneck check in one command.
- **TL;DR Summary & Smart Prescriptions (`fit`)**: Top 3-second verdict card, visual share bars, and smart relevance filtering (never spams gradient checkpointing advice when your model easily fits in VRAM).

---

## Installation

Install in your GPU Python environment (or globally on a server with `pipx` so typing `vramdoc` wakes it anywhere):

```bash
git clone https://github.com/<your-username>/vramdoc.git
cd vramdoc
pip install -e . --no-build-isolation --no-deps
```

`scan`, `watch`, and `doctor` lazy-load PyTorch so they launch in **< 0.8s**.

---

## CLI Quickstart

```bash
vramdoc                       # Instant grouped VRAM scan (auto zh/en)
vramdoc scan --all --cmd      # Multi-GPU server overview, user/cmd, cleanest GPU pick
vramdoc watch                 # 5s live animated bottleneck & leak telemetry (--duration 0 for continuous)
vramdoc doctor                # One-shot VRAM scan + 3s live checkup
vramdoc bench --quick         # Real GEMM TFLOPS, VRAM BW, PCIe Pageable vs Pinned, Ridge Points
vramdoc fit --preset gpt2_small --max-batch 32
vramdoc fit --target path/to/model.py:build_spec --target-batch 32
```

Add `--lang zh` or `--lang en` to any command, or `--json` for AI coding agents (Cursor / Claude Code / Antigravity).

---

## Real Verified RTX 3060 12GB Results

### `vramdoc bench --quick`
- **VRAM Copy Bandwidth:** `285.8 GB/s`
- **PCIe H2D Bandwidth:** `10.65 GB/s` (Pageable) → `23.80 GB/s` (Pinned)
- **GEMM Throughput & Roofline Ridge Points:**
  - `FP32`: `6.56 TFLOPS` (`23.0 FLOPs/Byte`)
  - `TF32`: `10.15 TFLOPS` (`35.5 FLOPs/Byte`)
  - `FP16`: `21.43 TFLOPS` (`75.0 FLOPs/Byte`)
  - `BF16`: `21.81 TFLOPS` (`76.3 FLOPs/Byte`)

### `vramdoc fit --preset gpt2_small --max-batch 32` (`162.64M params`, `seq=512`, Safe Budget `10741 MiB`)

| Recipe | Max Safe Batch | Peak Reserved | Step Time | Throughput |
| :--- | :---: | :---: | :---: | :---: |
| FP32 Baseline | 11 | 10688 MiB | 984.9 ms | 11.2 samples/s |
| AMP FP16 + Scaler | 15 | 10284 MiB | 548.8 ms | 27.3 samples/s |
| **AMP BF16 (Recommended)** | **15** | **10284 MiB** | **538.9 ms** | **27.8 samples/s (2.48x)** |
| AMP BF16 + GradCkpt | 20 | 10458 MiB | 781.8 ms | 25.6 samples/s |

### `vramdoc fit --preset resnet50 --max-batch 128` (`224x224`)

| Recipe | Max Safe Batch | Peak Reserved | Step Time | Throughput |
| :--- | :---: | :---: | :---: | :---: |
| FP32 Baseline | 101 | 9994 MiB | 593.1 ms | 170.3 samples/s |
| **AMP FP16 + Scaler (Recommended)** | **128+** | **6372 MiB** | **383.4 ms** | **333.8 samples/s (1.96x)** |
| AMP BF16 | 128+ | 6668 MiB | 413.5 ms | 309.6 samples/s |

---

## Python API (2-Line Integration)

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import vramdoc

report = vramdoc.diagnose(
    lambda: nn.Sequential(nn.Linear(1024, 2048), nn.GELU(), nn.Linear(2048, 10)),
    input_fn=lambda bs, dev: (torch.randn(bs, 1024, device=dev), torch.randint(0, 10, (bs,), device=dev)),
    loss_fn=F.cross_entropy,
    name="MyMLP",
    target_effective_batch=32,
)
print(report.recommended_recipe, "grad_accum=", report.recommended_grad_accum)
```

See [examples/custom_model_example.py](examples/custom_model_example.py) for a runnable example.

---

## Running Tests

```bash
pytest tests -v
```

## License

MIT
