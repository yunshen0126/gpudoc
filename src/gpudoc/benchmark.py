"""Empirical GPU Roofline micro-benchmark (compute, VRAM bandwidth, PCIe H2D)."""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    pass

_CACHE_PATH = Path.home() / ".gpudoc" / "hardware_profile.json"


@dataclass
class PrecisionBench:
    """Measured GEMM throughput and Roofline Ridge Point for one dtype."""

    precision: str
    tflops: float
    ridge_point_flops_per_byte: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class HardwareBenchmark:
    """Measured real-world ceilings for a specific CUDA GPU."""

    device_name: str
    compute_capability: str
    vram_bw_gbs: float
    pcie_pageable_gbs: float
    pcie_pinned_gbs: float
    precisions: list[PrecisionBench] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)
    quick: bool = False

    def get_precision(self, name: str) -> Optional[PrecisionBench]:
        for p in self.precisions:
            if p.precision == name:
                return p
        return None

    def to_dict(self) -> dict:
        return {
            "device_name": self.device_name,
            "compute_capability": self.compute_capability,
            "vram_bw_gbs": round(self.vram_bw_gbs, 1),
            "pcie_pageable_gbs": round(self.pcie_pageable_gbs, 2),
            "pcie_pinned_gbs": round(self.pcie_pinned_gbs, 2),
            "precisions": [p.to_dict() for p in self.precisions],
            "timestamp": self.timestamp,
            "quick": self.quick,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "HardwareBenchmark":
        return cls(
            device_name=data["device_name"],
            compute_capability=data["compute_capability"],
            vram_bw_gbs=float(data["vram_bw_gbs"]),
            pcie_pageable_gbs=float(data["pcie_pageable_gbs"]),
            pcie_pinned_gbs=float(data["pcie_pinned_gbs"]),
            precisions=[PrecisionBench(**p) for p in data.get("precisions", [])],
            timestamp=float(data.get("timestamp", 0.0)),
            quick=bool(data.get("quick", False)),
        )


def _measure_gemm_tflops(
    device: Any, dtype: Any, size: int, warmup: int, iters: int
) -> float:
    import torch

    a = torch.randn((size, size), device=device, dtype=dtype)
    b = torch.randn((size, size), device=device, dtype=dtype)
    for _ in range(warmup):
        _ = torch.matmul(a, b)
    torch.cuda.synchronize(device)

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        _ = torch.matmul(a, b)
    end.record()
    torch.cuda.synchronize(device)

    elapsed_s = max(start.elapsed_time(end) / 1000.0, 1e-9)
    flops = 2.0 * (size**3) * iters
    tflops = flops / elapsed_s / 1e12
    del a, b
    return round(tflops, 2)


def _measure_vram_bw_gbs(
    device: Any, size_mb: int, warmup: int, iters: int
) -> float:
    import torch

    num_floats = (size_mb * 1024 * 1024) // 4
    src = torch.empty(num_floats, device=device, dtype=torch.float32)
    dst = torch.empty(num_floats, device=device, dtype=torch.float32)
    src.fill_(1.0)
    for _ in range(warmup):
        dst.copy_(src)
    torch.cuda.synchronize(device)

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        dst.copy_(src)
    end.record()
    torch.cuda.synchronize(device)

    elapsed_s = max(start.elapsed_time(end) / 1000.0, 1e-9)
    # 1 read + 1 write per copy_
    total_bytes = 2.0 * num_floats * 4.0 * iters
    bw_gbs = total_bytes / elapsed_s / 1e9
    del src, dst
    return round(bw_gbs, 1)


def _measure_pcie_h2d_gbs(
    device: Any, size_mb: int, pinned: bool, warmup: int, iters: int
) -> float:
    import torch

    num_floats = (size_mb * 1024 * 1024) // 4
    host = torch.empty(num_floats, dtype=torch.float32, pin_memory=pinned)
    host.fill_(1.0)
    for _ in range(warmup):
        _ = host.to(device, non_blocking=False)
    torch.cuda.synchronize(device)

    t0 = time.perf_counter()
    for _ in range(iters):
        _ = host.to(device, non_blocking=False)
    torch.cuda.synchronize(device)
    elapsed_s = max(time.perf_counter() - t0, 1e-9)

    total_bytes = float(num_floats * 4 * iters)
    bw_gbs = total_bytes / elapsed_s / 1e9
    del host
    return round(bw_gbs, 2)


def load_cached_benchmark(device_name: str, cache_path: Path = _CACHE_PATH) -> Optional[HardwareBenchmark]:
    """Load cached hardware benchmark matching ``device_name`` if present."""
    if not cache_path.exists():
        return None
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        entry = data.get(device_name)
        if entry:
            return HardwareBenchmark.from_dict(entry)
    except Exception:
        return None
    return None


def save_cached_benchmark(bench: HardwareBenchmark, cache_path: Path = _CACHE_PATH) -> None:
    """Save hardware benchmark JSON keyed by GPU name."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    data = {}
    if cache_path.exists():
        try:
            data = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            data = {}
    data[bench.device_name] = bench.to_dict()
    cache_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def run_benchmark(
    device_index: int = 0,
    quick: bool = False,
    save_cache: bool = True,
    cache_path: Path = _CACHE_PATH,
) -> HardwareBenchmark:
    """Measure real GEMM TFLOPS, VRAM bandwidth, PCIe H2D bandwidth, and Ridge Points."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA/ROCm GPU is not available; gpudoc bench requires PyTorch with GPU support.")

    device = torch.device(f"cuda:{device_index}")
    props = torch.cuda.get_device_properties(device)
    cc_str = f"{props.major}.{props.minor}"
    is_rocm = bool(getattr(torch.version, "hip", None))

    gemm_size = 2048 if quick else 4096
    gemm_warmup = 3
    gemm_iters = 5 if quick else 12
    bw_mb = 128 if quick else 256
    pcie_mb = 64 if quick else 128
    io_iters = 5 if quick else 10

    vram_bw = _measure_vram_bw_gbs(device, size_mb=bw_mb, warmup=2, iters=io_iters)
    pcie_pageable = _measure_pcie_h2d_gbs(device, size_mb=pcie_mb, pinned=False, warmup=1, iters=io_iters)
    pcie_pinned = _measure_pcie_h2d_gbs(device, size_mb=pcie_mb, pinned=True, warmup=1, iters=io_iters)

    precisions: list[PrecisionBench] = []
    cuda_matmul = getattr(getattr(torch.backends, "cuda", None), "matmul", None)
    orig_tf32 = getattr(cuda_matmul, "allow_tf32", False)
    try:
        # Strict FP32
        if cuda_matmul is not None and hasattr(cuda_matmul, "allow_tf32"):
            cuda_matmul.allow_tf32 = False
        fp32_tflops = _measure_gemm_tflops(device, torch.float32, gemm_size, gemm_warmup, gemm_iters)
        precisions.append(
            PrecisionBench(
                precision="fp32",
                tflops=fp32_tflops,
                ridge_point_flops_per_byte=round((fp32_tflops * 1000.0) / max(vram_bw, 1e-6), 1),
            )
        )

        # TF32 (Ampere+ CC >= 8.0 on NVIDIA)
        if props.major >= 8 and not is_rocm and cuda_matmul is not None:
            try:
                cuda_matmul.allow_tf32 = True
                tf32_tflops = _measure_gemm_tflops(device, torch.float32, gemm_size, gemm_warmup, gemm_iters)
                precisions.append(
                    PrecisionBench(
                        precision="tf32",
                        tflops=tf32_tflops,
                        ridge_point_flops_per_byte=round((tf32_tflops * 1000.0) / max(vram_bw, 1e-6), 1),
                    )
                )
            except RuntimeError:
                pass

        # FP16 Tensor Core / Matrix Core
        try:
            fp16_tflops = _measure_gemm_tflops(device, torch.float16, gemm_size, gemm_warmup, gemm_iters)
            precisions.append(
                PrecisionBench(
                    precision="fp16",
                    tflops=fp16_tflops,
                    ridge_point_flops_per_byte=round((fp16_tflops * 1000.0) / max(vram_bw, 1e-6), 1),
                )
            )
        except RuntimeError:
            pass

        # BF16 Tensor Core / Matrix Core
        bf16_ok = False
        try:
            bf16_ok = bool(torch.cuda.is_bf16_supported())
        except Exception:
            bf16_ok = False
        if bf16_ok:
            try:
                bf16_tflops = _measure_gemm_tflops(device, torch.bfloat16, gemm_size, gemm_warmup, gemm_iters)
                precisions.append(
                    PrecisionBench(
                        precision="bf16",
                        tflops=bf16_tflops,
                        ridge_point_flops_per_byte=round((bf16_tflops * 1000.0) / max(vram_bw, 1e-6), 1),
                    )
                )
            except RuntimeError:
                pass
    finally:
        if cuda_matmul is not None and hasattr(cuda_matmul, "allow_tf32"):
            cuda_matmul.allow_tf32 = orig_tf32
        torch.cuda.empty_cache()

    result = HardwareBenchmark(
        device_name=props.name,
        compute_capability=cc_str,
        vram_bw_gbs=vram_bw,
        pcie_pageable_gbs=pcie_pageable,
        pcie_pinned_gbs=pcie_pinned,
        precisions=precisions,
        quick=quick,
    )
    if save_cache and not os.environ.get("GPUDOC_NO_CACHE"):
        try:
            save_cached_benchmark(result, cache_path=cache_path)
        except Exception:
            pass
    return result
