"""Multi-vendor GPU adapter & non-NVML telemetry tests (no real GPU or torch required)."""

import json
import subprocess
import sys
from unittest.mock import patch

import pytest

from gpudoc.benchmark import HardwareBenchmark, load_cached_benchmark
from gpudoc.scanner import (
    GpuDeviceInfo,
    _get_gpu_info_windows_wmi,
    _parse_reg_vram_bytes,
    _parse_rocm_smi_json,
    _parse_xpu_smi_json,
    get_gpu_count,
    get_gpu_info,
    resolve_physical_device_index,
)
from gpudoc.watcher import _read_nvml_sample


def test_parse_rocm_smi_json_multi_gpu():
    raw = json.dumps(
        {
            "card0": {
                "Card Series": "AMD Radeon RX 7900 XTX",
                "VRAM Total Memory (B)": str(24 * 1024**3),
                "VRAM Total Used Memory (B)": str(4 * 1024**3),
                "GPU use (%)": "67",
                "Temperature (Sensor edge) (C)": "58.0",
                "Firmware Version": "24.20",
            },
            "card1": {
                "Card Series": "AMD Instinct MI300X",
                "VRAM Total Memory (B)": str(192 * 1024**3),
                "VRAM Total Used Memory (B)": str(16 * 1024**3),
                "GPU use (%)": "91",
                "Temperature (Sensor junction) (C)": "71.5",
            },
        }
    )
    d0 = _parse_rocm_smi_json(raw, device_index=0)
    assert d0 is not None
    assert "7900 XTX" in d0.name
    assert d0.total_mb == pytest.approx(24576.0, rel=0.01)
    assert d0.used_mb == pytest.approx(4096.0, rel=0.01)
    assert d0.free_mb == pytest.approx(20480.0, rel=0.01)
    assert d0.utilization_pct == 67.0
    assert d0.temperature_c == 58.0
    assert d0.driver_model == "ROCm"

    d1 = _parse_rocm_smi_json(raw, device_index=1)
    assert d1 is not None
    assert "MI300X" in d1.name
    assert d1.total_mb == pytest.approx(196608.0, rel=0.01)
    assert d1.utilization_pct == 91.0
    assert d1.temperature_c == 71.5
    assert _parse_rocm_smi_json("not-json", 0) is None


def test_parse_xpu_smi_json_intel_arc():
    raw = json.dumps(
        {
            "device_list": [
                {
                    "device_id": 0,
                    "device_name": "Intel(R) Arc(TM) A770 Graphics",
                    "memory_physical_size_byte": 16 * 1024**3,
                    "memory_used_byte": 2 * 1024**3,
                    "driver_version": "1.3.28",
                }
            ]
        }
    )
    info = _parse_xpu_smi_json(raw, device_index=0)
    assert info is not None
    assert "A770" in info.name
    assert info.total_mb == pytest.approx(16384.0, rel=0.01)
    assert info.used_mb == pytest.approx(2048.0, rel=0.01)
    assert info.driver_model == "Intel XPU"
    assert info.driver_version == "1.3.28"


def test_windows_wmi_non_nvidia_adapter_and_reg_bytes():
    assert _parse_reg_vram_bytes(24 * 1024**3) == 24 * 1024**3
    assert _parse_reg_vram_bytes((16 * 1024**3).to_bytes(8, "little")) == 16 * 1024**3
    assert _parse_reg_vram_bytes(None) == 0

    fake_adapters = [{"name": "AMD Radeon RX 7900 XTX", "total_mb": 24576.0, "driver_version": "31.0.24002"}]
    with (
        patch("gpudoc.scanner._list_windows_wddm_adapters", return_value=fake_adapters),
        patch("gpudoc.scanner.get_windows_process_vram", return_value={101: (1536.0, 20.0)}),
    ):
        info = _get_gpu_info_windows_wmi(0)
        assert info is not None
        assert info.name == "AMD Radeon RX 7900 XTX"
        assert info.driver_model == "WDDM"
        assert info.total_mb == 24576.0
        assert info.used_mb == 1536.0
        assert info.free_mb == 23040.0
        assert _get_gpu_info_windows_wmi(1) is None


def test_hip_and_rocr_visible_devices_mapping(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "1,3")
    assert resolve_physical_device_index(0) == 1
    assert resolve_physical_device_index(1) == 3

    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "2")
    assert resolve_physical_device_index(0) == 2


def test_get_gpu_info_and_count_vendor_fallback_chain(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)

    rocm_dev = GpuDeviceInfo(0, "AMD RX 7900 XTX", 24576.0, 1024.0, 23552.0, 12.0, 50.0, driver_model="ROCm")
    xpu_dev = GpuDeviceInfo(0, "Intel Arc A770", 16384.0, 512.0, 15872.0, driver_model="Intel XPU")

    with (
        patch("pynvml.nvmlInit", side_effect=RuntimeError("no nvml")),
        patch("gpudoc.scanner._get_gpu_info_nvidia_smi", side_effect=FileNotFoundError("no nvidia-smi")),
    ):
        with patch("gpudoc.scanner._get_gpu_info_rocm_smi", return_value=rocm_dev):
            assert get_gpu_info(0).driver_model == "ROCm"
        with (
            patch("gpudoc.scanner._get_gpu_info_rocm_smi", return_value=None),
            patch("gpudoc.scanner._get_gpu_info_xpu_smi", return_value=xpu_dev),
        ):
            assert get_gpu_info(0).driver_model == "Intel XPU"

    with patch("pynvml.nvmlInit", side_effect=RuntimeError("no nvml")):
        with patch("gpudoc.scanner._get_rocm_gpu_count", return_value=2):
            assert get_gpu_count() == 2
        with (
            patch("gpudoc.scanner._get_rocm_gpu_count", return_value=0),
            patch("gpudoc.scanner._get_xpu_gpu_count", return_value=1),
        ):
            assert get_gpu_count() == 1
        with (
            patch("gpudoc.scanner._get_rocm_gpu_count", return_value=0),
            patch("gpudoc.scanner._get_xpu_gpu_count", return_value=0),
            patch("gpudoc.scanner.get_apple_silicon_gpu_info", return_value=None),
            patch("gpudoc.scanner._list_windows_wddm_adapters", return_value=[]),
        ):
            assert get_gpu_count() == 0

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    assert get_gpu_count() == 0


def test_watcher_non_nvml_sample_fallback():
    mock_dev = GpuDeviceInfo(
        index=0,
        name="AMD Radeon RX 7900 XTX",
        total_mb=24576.0,
        used_mb=4096.0,
        free_mb=20480.0,
        utilization_pct=42.5,
        temperature_c=61.0,
        power_draw_w=190.0,
        driver_model="ROCm",
    )
    with (
        patch("pynvml.nvmlInit", side_effect=RuntimeError("no nvml")),
        patch("gpudoc.watcher.get_gpu_info", return_value=mock_dev),
    ):
        util, mem_u, used_mb, temp, pwr, clk = _read_nvml_sample(0)
        assert util == 42.5
        assert mem_u == 0.0
        assert used_mb == 4096.0
        assert temp == 61.0
        assert pwr == 190.0
        assert clk is None


def test_benchmark_module_imports_and_loads_cache_without_torch(tmp_path):
    cache_file = tmp_path / "hw.json"
    bench = HardwareBenchmark(device_name="GTX 1080 Ti", compute_capability="6.1", vram_bw_gbs=400.0, pcie_pageable_gbs=8.0, pcie_pinned_gbs=12.0)
    cache_file.write_text(json.dumps({"GTX 1080 Ti": bench.to_dict()}), encoding="utf-8")
    loaded = load_cached_benchmark("GTX 1080 Ti", cache_path=cache_file)
    assert loaded is not None and loaded.compute_capability == "6.1"

    code = (
        "import sys; sys.modules['torch'] = None; "
        "from pathlib import Path; from gpudoc.benchmark import load_cached_benchmark; "
        f"res = load_cached_benchmark('GTX 1080 Ti', Path({repr(str(cache_file))})); "
        "assert res is not None and res.vram_bw_gbs == 400.0"
    )
    proc = subprocess.run([sys.executable, "-c", code], text=True, capture_output=True, timeout=15)
    assert proc.returncode == 0, proc.stderr
