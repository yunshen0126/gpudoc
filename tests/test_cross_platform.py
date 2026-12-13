"""Cross-platform hardening tests (CUDA_VISIBLE_DEVICES, Apple Silicon, CPU-only, torch-free CLI)."""

import json
import subprocess
import sys
from unittest.mock import patch

import pytest

from gpudoc.estimator import estimate_can_i_run
from gpudoc.scanner import (
    GpuDeviceInfo,
    ScanReport,
    get_apple_silicon_gpu_info,
    get_gpu_info,
    resolve_physical_device_index,
)


def test_cuda_visible_devices_mapping(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,5")
    assert resolve_physical_device_index(0) == 2
    assert resolve_physical_device_index(1) == 5
    assert resolve_physical_device_index(3) == 3

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-abc-123")
    assert resolve_physical_device_index(0) == 0

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert resolve_physical_device_index(0) == 0


def test_cpu_only_fallback_and_helpful_estimator_error():
    with (
        patch("pynvml.nvmlInit", side_effect=RuntimeError("no nvml")),
        patch("gpudoc.scanner._get_gpu_info_nvidia_smi", side_effect=FileNotFoundError("no nvidia-smi")),
        patch("gpudoc.scanner._get_gpu_info_rocm_smi", return_value=None),
        patch("gpudoc.scanner._get_gpu_info_xpu_smi", return_value=None),
        patch("gpudoc.scanner.get_apple_silicon_gpu_info", return_value=None),
        patch("gpudoc.scanner._get_gpu_info_windows_wmi", return_value=None),
    ):
        info = get_gpu_info(0)
        assert info.driver_model == "CPU"
        assert info.total_mb == 0.0

    cpu_scan = ScanReport(device=GpuDeviceInfo(0, "CPU-only", 0.0, 0.0, 0.0, driver_model="CPU"))
    with patch("gpudoc.estimator.scan_gpu", return_value=cpu_scan):
        with pytest.raises(ValueError, match="--vram-gb"):
            estimate_can_i_run("qwen2.5-7b", allow_network=False)


def test_apple_silicon_unified_memory_detection():
    class FakeVM:
        total = 32 * 1024 ** 3
        available = 24 * 1024 ** 3

    with patch("sys.platform", "darwin"), patch("psutil.virtual_memory", return_value=FakeVM()), patch(
        "subprocess.check_output", return_value="Apple M3 Max\n"
    ):
        info = get_apple_silicon_gpu_info()
        assert info is not None
        assert "Apple M3 Max" in info.name
        assert info.driver_model == "Apple Unified Memory"
        assert info.total_mb == pytest.approx(24576.0, rel=0.01)


def test_core_commands_run_without_torch():
    # Block `import torch` inside a child Python process and confirm gpudoc can & mcp succeed
    code = (
        "import sys; sys.modules['torch'] = None; "
        "from click.testing import CliRunner; from gpudoc.cli import main; "
        "r = CliRunner().invoke(main, ['can', 'qwen2.5-7b', '--vram-gb', '12', '--offline', '--json']); "
        "assert r.exit_code == 0, r.output; print(r.output)"
    )
    proc = subprocess.run([sys.executable, "-c", code], text=True, capture_output=True, timeout=15)
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["model"]["name"] == "Qwen2.5-7B"
