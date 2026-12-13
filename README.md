# vramdoc

**VRAM Doctor for 8GB–16GB PyTorch Users & Shared GPU Servers.**

Stop guessing batch sizes, hunting invisible Windows `nvidia-smi` `N/A` VRAM consumers, or debugging slow/leaking training runs blind. `vramdoc` diagnoses where your GPU memory goes, finds the exact safe batch boundary (before Windows WDDM silently spills to system RAM), profiles live runtime slowdowns on workstations or multi-GPU Linux servers, and emits structured `--json` diagnostics for both humans and AI coding agents.

---

## Why `vramdoc`?

1. **Windows `nvidia-smi` shows `N/A` for every process**  
   `vramdoc scan` queries native Windows PDH GPU counters (`\GPU Process Memory(*)\Dedicated Usage` and `Shared Usage`) in <1s to expose every desktop VRAM consumer (`dwm.exe`, `wallpaper64.exe`, browsers, Office, Electron apps) and flags reclaimable memory before you train.
2. **Windows WDDM silently spills VRAM to System RAM instead of throwing OOM**  
   On 8GB–12GB cards, PyTorch often appears "not to OOM" while actually spilling gigabytes over PCIe into WDDM Shared GPU Memory — dropping step speed by 5x–10x. `vramdoc fit` enforces strict physical VRAM budgets + PDH Shared-Usage spill checks.
3. **Shared Linux servers hide zombie notebooks & noisy neighbors**  
   Install once on a server (`pip install` / `pipx install`) and run `vramdoc` from anywhere:
   - `vramdoc scan --all --cmd` shows per-GPU free memory, owner username, truncated command line, suspected idle/zombie processes (`ZOMBIE?`), and recommends the cleanest GPU.
   - `vramdoc watch` samples NVML clock throttle registers, GPU/memory utilization, VRAM monotonic growth (leak trend), and host CPU contenders to tell you *why* a running job is slow.
4. **AI coding agents need live ground-truth telemetry**  
   Every command supports `--json` so tools like Cursor, Claude Code, or Antigravity can inspect real hardware ceilings and runtime bottlenecks instead of guessing.

---

## Installation

Install directly from source in your GPU Python environment (or globally on a server via `pipx` so `vramdoc` works in any directory):

```bash
git clone https://github.com/<your-username>/vramdoc.git
cd vramdoc
pip install -e . --no-build-isolation --no-deps
```

Core dependencies: `click`, `rich`, `psutil`, `nvidia-ml-py` (plus `torch` for `bench` and `fit`; `scan` and `watch` lazy-load `torch` so they start in <1 second).

---

## CLI Quickstart

### 1. Find hidden VRAM consumers & multi-GPU zombie processes
```bash
vramdoc scan              # Single GPU per-process VRAM attribution & reclaimable MB
vramdoc scan --all --cmd  # Multi-GPU server overview + user/cmdline + cleanest GPU pick
```

### 2. Catch what is slowing down a running job
```bash
vramdoc watch --duration 10 --interval 0.5
vramdoc watch --pid 12345 --json   # Machine-readable diagnosis for AI agents
```
Detects:
- `THERMAL_THROTTLE` / `POWER_CAP` (via NVML hardware clock throttle bitmasks)
- `GPU_STARVATION` (sawtooth/low GPU utilization from DataLoader/CPU sync stalls, while ignoring pure desktop GUI idle load)
- `VRAM_LEAK_TREND` (monotonic VRAM climb over the sampling window)
- `HOST_CPU_CONTENTION` (noisy-neighbor host processes starving DataLoader workers)
- `WDDM_SHARED_SPILL` (silent overflow into Windows system RAM)

### 3. Measure real hardware Roofline ceilings
```bash
vramdoc bench --quick
```

Measured on **NVIDIA GeForce RTX 3060 12GB** (SM 8.6, Windows WDDM, `--quick`):
- **VRAM Copy Bandwidth:** `285.8 GB/s`
- **PCIe H2D Bandwidth:** `10.65 GB/s` (Pageable) → `23.8 GB/s` (Pinned)
- **GEMM Throughput & Ridge Points:**
  - `FP32`: `6.56 TFLOPS` (`23.0 FLOPs/Byte`)
  - `TF32`: `10.15 TFLOPS` (`35.5 FLOPs/Byte`)
  - `FP16`: `21.43 TFLOPS` (`75.0 FLOPs/Byte`)
  - `BF16`: `21.81 TFLOPS` (`76.3 FLOPs/Byte`)

### 4. Dissect PyTorch VRAM & auto-tune max safe batch size
```bash
vramdoc fit --preset resnet50 --max-batch 128
vramdoc fit --preset gpt2_small --max-batch 32
vramdoc fit --target path/to/your_model.py:build_spec --target-batch 32
```

#### Real RTX 3060 12GB Results — `gpt2_small` (~124M / 162.64M params, `seq=512`, Safe Budget `10741 MiB`)

| Recipe | Max Safe Batch | Peak Reserved | Step Time | Throughput |
| :--- | :---: | :---: | :---: | :---: |
| FP32 Baseline | 11 | 10688 MiB | 984.9 ms | 11.2 samples/s |
| AMP FP16 + Scaler | 15 | 10284 MiB | 548.8 ms | 27.3 samples/s |
| **AMP BF16 (Recommended)** | **15** | **10284 MiB** | **538.9 ms** | **27.8 samples/s (2.48x)** |
| AMP BF16 + GradCkpt | 20 | 10458 MiB | 781.8 ms | 25.6 samples/s |

#### Real RTX 3060 12GB Results — `resnet50` (`224x224`)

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

See [examples/custom_model_example.py](examples/custom_model_example.py) for a full runnable example.

---

## Running Tests

```bash
pytest tests -v
```

## License

MIT
