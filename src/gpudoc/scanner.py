"""GPU status and per-process VRAM scanner.

On Windows (WDDM), ``nvidia-smi`` reports per-process memory as ``N/A``.
This module uses Windows Performance Data Helper (PDH) English counters via
``ctypes.windll.pdh`` to extract exact per-process Dedicated and Shared GPU
memory usage, and uses NVML on Linux.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

import psutil

_PDH_FMT_LARGE = 0x00000400
_PDH_MORE_DATA = 0x800007D2
_INSTANCE_RE = re.compile(r"pid_(\d+)_luid_.*_phys_(\d+)", re.IGNORECASE)

_SYSTEM_ESSENTIAL = {
    "dwm.exe",
    "csrss.exe",
    "explorer.exe",
    "shellhost.exe",
    "startmenuexperiencehost.exe",
    "searchhost.exe",
    "textinputhost.exe",
    "applicationframehost.exe",
    "shellexperiencehost.exe",
    "crossdeviceresume.exe",
    "tabtip.exe",
    "sihost.exe",
    "lockapp.exe",
}

_RECLAIMABLE_HIGH = {
    "wallpaper64.exe": "Pause/quit Wallpaper Engine (also reduces dwm.exe VRAM & idle GPU util)",
    "wallpaper32.exe": "Pause/quit Wallpaper Engine (also reduces dwm.exe VRAM & idle GPU util)",
    "nvidia overlay.exe": "Disable NVIDIA App In-Game Overlay to free GPU memory",
    "obs64.exe": "Close OBS Studio when not recording",
    "obs32.exe": "Close OBS Studio when not recording",
    "ollama.exe": "Unload idle Ollama models (ollama stop <model>)",
    "ollama_llama_server.exe": "Stop idle Ollama runner process (ollama stop <model>)",
    "lm studio.exe": "Unload model in LM Studio before training",
    "steam.exe": "Close Steam client if not gaming",
    "steamwebhelper.exe": "Close Steam web helper / client if not gaming",
}

_RECLAIMABLE_APP = {
    "msedge.exe": "Close unused Edge tabs or disable hardware acceleration",
    "chrome.exe": "Close unused Chrome tabs or disable hardware acceleration",
    "firefox.exe": "Close unused Firefox tabs",
    "msedgewebview2.exe": "Embedded WebView2 app using GPU acceleration",
    "winword.exe": "Close Word or disable Office hardware graphics acceleration",
    "excel.exe": "Close Excel when running tight VRAM jobs",
    "powerpnt.exe": "Close PowerPoint when running tight VRAM jobs",
    "weixin.exe": "WeChat desktop GPU acceleration",
    "wechatex.exe": "WeChat mini-program / web runtime",
    "wechatappex.exe": "WeChat mini-program / web runtime",
    "qq.exe": "QQ desktop GPU acceleration",
    "code.exe": "VS Code Electron GPU compositor",
    "antigravity.exe": "IDE Electron GPU compositor",
    "flclash.exe": "GUI proxy client hardware acceleration",
    "cefrendererprocess.exe": "Embedded CEF renderer process",
    "imeservice.exe": "Input method GPU rendering service",
    "gameviewerserver.exe": "Remote desktop / streaming GPU service (close if idle)",
    "todesk.exe": "ToDesk remote desktop client GPU rendering",
    "todesk_service.exe": "ToDesk remote desktop service",
    "sunloginclient.exe": "Sunlogin remote desktop GPU rendering",
    "parsecd.exe": "Parsec streaming GPU encoder/renderer",
    "rustdesk.exe": "RustDesk remote desktop GPU rendering",
    "sunshine.exe": "Sunshine game streaming GPU encoder",
    "moonlight.exe": "Moonlight streaming GPU decoder",
}

_AI_COMPUTE = {
    "python.exe",
    "python",
    "python3",
    "python3.exe",
}


@dataclass
class GpuDeviceInfo:
    """Physical GPU telemetry summary."""

    index: int
    name: str
    total_mb: float
    used_mb: float
    free_mb: float
    utilization_pct: Optional[float] = None
    temperature_c: Optional[float] = None
    power_draw_w: Optional[float] = None
    power_limit_w: Optional[float] = None
    driver_model: str = "Unknown"
    driver_version: str = "Unknown"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ProcessVramInfo:
    """Per-process GPU memory attribution."""

    pid: int
    name: str
    dedicated_mb: float
    shared_mb: float
    category: str
    hint: str
    reclaimable: bool
    exe: str = ""
    username: str = ""
    cmdline: str = ""
    cpu_pct: Optional[float] = None
    status: str = ""
    suspected_zombie: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ProcessGroup:
    """Merged per-application GPU memory usage across multiple PIDs."""

    name: str
    pids: list[int]
    count: int
    dedicated_mb: float
    shared_mb: float
    category: str
    hint: str
    reclaimable: bool
    suspected_zombie: bool = False
    username: str = ""
    cmdline: str = ""


def group_processes(processes: list[ProcessVramInfo]) -> list[ProcessGroup]:
    """Merge processes sharing the same executable name (case-insensitive)."""
    buckets: dict[str, list[ProcessVramInfo]] = {}
    for p in processes:
        key = p.name.strip().lower()
        buckets.setdefault(key, []).append(p)

    groups: list[ProcessGroup] = []
    for items in buckets.values():
        items_sorted = sorted(items, key=lambda x: x.dedicated_mb, reverse=True)
        lead = items_sorted[0]
        groups.append(
            ProcessGroup(
                name=lead.name,
                pids=[x.pid for x in items_sorted],
                count=len(items_sorted),
                dedicated_mb=round(sum(x.dedicated_mb for x in items_sorted), 1),
                shared_mb=round(sum(x.shared_mb for x in items_sorted), 1),
                category=lead.category,
                hint=lead.hint,
                reclaimable=any(x.reclaimable for x in items_sorted),
                suspected_zombie=any(x.suspected_zombie for x in items_sorted),
                username=lead.username,
                cmdline=lead.cmdline,
            )
        )
    groups.sort(key=lambda g: (g.dedicated_mb, g.shared_mb), reverse=True)
    return groups


@dataclass
class ScanReport:
    """Complete GPU VRAM radar scan result."""

    device: GpuDeviceInfo
    processes: list[ProcessVramInfo] = field(default_factory=list)
    reclaimable_mb: float = 0.0
    reclaimable_high_mb: float = 0.0
    total_shared_mb: float = 0.0
    tips: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "device": self.device.to_dict(),
            "processes": [p.to_dict() for p in self.processes],
            "reclaimable_mb": round(self.reclaimable_mb, 1),
            "reclaimable_high_mb": round(self.reclaimable_high_mb, 1),
            "total_shared_mb": round(self.total_shared_mb, 1),
            "tips": list(self.tips),
        }


def parse_pdh_instance_name(instance_name: str) -> Optional[tuple[int, int]]:
    """Parse ``pid_<PID>_luid_..._phys_<PHYS>`` from a Windows PDH GPU counter."""
    match = _INSTANCE_RE.search(instance_name or "")
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


def classify_process(name: str, exe: str = "") -> tuple[str, str, bool]:
    """Classify a GPU-consuming process into actionable categories."""
    base = os.path.basename(exe or name).strip().lower()
    if not base and name:
        base = name.strip().lower()

    if base in _SYSTEM_ESSENTIAL:
        return ("system_essential", "Windows core desktop/shell process (keep running)", False)
    if base in _RECLAIMABLE_HIGH:
        return ("reclaimable_high", _RECLAIMABLE_HIGH[base], True)
    if base in _RECLAIMABLE_APP:
        return ("reclaimable_app", _RECLAIMABLE_APP[base], True)
    if base in _AI_COMPUTE:
        return ("ai_compute", "Python compute runtime (active PyTorch/AI process)", False)
    return ("other", "Background GPU-accelerated process", False)


def _get_gpu_info_nvidia_smi(device_index: int) -> GpuDeviceInfo:
    """Fallback GPU telemetry parser using ``nvidia-smi`` CLI."""
    fields = [
        "name",
        "memory.total",
        "memory.used",
        "memory.free",
        "utilization.gpu",
        "temperature.gpu",
        "power.draw",
        "power.limit",
        "driver_version",
    ]
    cmd = [
        "nvidia-smi",
        f"--id={device_index}",
        f"--query-gpu={','.join(fields)}",
        "--format=csv,noheader,nounits",
    ]
    out = subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT, timeout=5)
    line = out.strip().splitlines()[0]
    parts = [p.strip() for p in line.split(",")]

    def _f(val: str) -> Optional[float]:
        try:
            return float(val)
        except ValueError:
            return None

    return GpuDeviceInfo(
        index=device_index,
        name=parts[0],
        total_mb=float(parts[1]),
        used_mb=float(parts[2]),
        free_mb=float(parts[3]),
        utilization_pct=_f(parts[4]),
        temperature_c=_f(parts[5]),
        power_draw_w=_f(parts[6]),
        power_limit_w=_f(parts[7]),
        driver_model="WDDM" if sys.platform == "win32" else "TCC/Linux",
        driver_version=parts[8] if len(parts) > 8 else "Unknown",
    )


def resolve_physical_device_index(logical_index: int = 0) -> int:
    """Map logical GPU index via CUDA/HIP/ROCR visible device env vars when integer indices are set."""
    raw = (
        os.environ.get("CUDA_VISIBLE_DEVICES")
        or os.environ.get("HIP_VISIBLE_DEVICES")
        or os.environ.get("ROCR_VISIBLE_DEVICES")
        or ""
    ).strip()
    if not raw or raw.lower() in ("none", "-1"):
        return logical_index
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if 0 <= logical_index < len(parts):
        try:
            return int(parts[logical_index])
        except ValueError:
            return logical_index
    return logical_index


_VIRTUAL_DISPLAY_KEYWORDS = (
    "microsoft basic",
    "hyper-v",
    "remote display",
    "virtual",
    "parsec",
    "gameviewer",
    "idd",
    "citrix",
    "vmware",
    "vbox",
    "qxl",
    "rdp",
    "mirror",
    "indirect display",
)


def _safe_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        return float(str(val).strip().rstrip("%C"))
    except (TypeError, ValueError):
        return None


def _parse_rocm_smi_json(raw: str, device_index: int = 0) -> Optional[GpuDeviceInfo]:
    """Parse ``rocm-smi --showmeminfo vram --showuse --showtemp --showproductname --json``."""
    try:
        data = json.loads(raw)
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    cards = sorted(
        (k for k in data if str(k).lower().startswith("card")),
        key=lambda k: int(re.sub(r"\D+", "", str(k)) or "0"),
    )
    if not cards:
        return None
    key = f"card{device_index}" if f"card{device_index}" in data else (cards[device_index] if device_index < len(cards) else None)
    if key is None:
        return None
    entry = data.get(key) or {}
    if not isinstance(entry, dict):
        return None

    name = (
        entry.get("Card Series")
        or entry.get("Card series")
        or entry.get("Card Model")
        or entry.get("Card model")
        or entry.get("Market Name")
        or f"AMD ROCm GPU {device_index}"
    )
    total_b = _safe_float(entry.get("VRAM Total Memory (B)")) or 0.0
    used_b = _safe_float(entry.get("VRAM Total Used Memory (B)")) or 0.0
    if total_b <= 0.0:
        return None
    mib = 1024.0 * 1024.0
    total_mb = round(total_b / mib, 1)
    used_mb = round(min(total_b, max(0.0, used_b)) / mib, 1)
    free_mb = round(max(0.0, total_mb - used_mb), 1)
    util = _safe_float(entry.get("GPU use (%)"))
    temp = _safe_float(
        entry.get("Temperature (Sensor edge) (C)")
        or entry.get("Temperature (Sensor junction) (C)")
        or entry.get("Temperature (Sensor memory) (C)")
    )
    return GpuDeviceInfo(
        index=device_index,
        name=str(name).strip(),
        total_mb=total_mb,
        used_mb=used_mb,
        free_mb=free_mb,
        utilization_pct=util,
        temperature_c=temp,
        driver_model="ROCm",
        driver_version=str(entry.get("Firmware Version") or "ROCm").strip(),
    )


def _get_gpu_info_rocm_smi(device_index: int = 0) -> Optional[GpuDeviceInfo]:
    """Query AMD ROCm GPUs via ``rocm-smi`` JSON output."""
    if not shutil.which("rocm-smi"):
        return None
    try:
        out = subprocess.check_output(
            ["rocm-smi", "--showmeminfo", "vram", "--showuse", "--showtemp", "--showproductname", "--json"],
            text=True,
            stderr=subprocess.STDOUT,
            timeout=4,
        )
    except Exception:
        return None
    return _parse_rocm_smi_json(out, device_index=device_index)


def _get_rocm_gpu_count() -> int:
    if not shutil.which("rocm-smi"):
        return 0
    try:
        out = subprocess.check_output(
            ["rocm-smi", "--showproductname", "--json"],
            text=True,
            stderr=subprocess.STDOUT,
            timeout=4,
        )
        data = json.loads(out)
        if not isinstance(data, dict):
            return 0
        cnt = sum(1 for k in data if str(k).lower().startswith("card"))
        raw_vis = (os.environ.get("HIP_VISIBLE_DEVICES") or os.environ.get("ROCR_VISIBLE_DEVICES") or "").strip()
        if raw_vis and cnt > 0:
            parts = [p.strip() for p in raw_vis.split(",") if p.strip()]
            if parts:
                return min(cnt, len(parts))
        return cnt
    except Exception:
        return 0


def _parse_xpu_smi_json(raw: str, device_index: int = 0) -> Optional[GpuDeviceInfo]:
    """Parse ``xpu-smi discovery --json`` output for Intel Arc / Data Center GPU Max."""
    try:
        data = json.loads(raw)
    except Exception:
        return None
    devs = data.get("device_list") if isinstance(data, dict) else None
    if not isinstance(devs, list) or not devs:
        return None
    target = None
    for d in devs:
        if isinstance(d, dict) and d.get("device_id") == device_index:
            target = d
            break
    if target is None and 0 <= device_index < len(devs) and isinstance(devs[device_index], dict):
        target = devs[device_index]
    if not isinstance(target, dict):
        return None

    name = str(target.get("device_name") or f"Intel XPU {device_index}").strip()
    mem_b = _safe_float(target.get("memory_physical_size_byte") or target.get("memory_physical_size"))
    if mem_b is None or mem_b <= 0:
        return None
    mib = 1024.0 * 1024.0
    total_mb = round(mem_b / mib, 1)
    used_b = _safe_float(target.get("memory_used_byte")) or 0.0
    used_mb = round(min(mem_b, max(0.0, used_b)) / mib, 1)
    return GpuDeviceInfo(
        index=device_index,
        name=name,
        total_mb=total_mb,
        used_mb=used_mb,
        free_mb=round(max(0.0, total_mb - used_mb), 1),
        driver_model="Intel XPU",
        driver_version=str(target.get("driver_version") or "Intel XPU").strip(),
    )


def _get_gpu_info_xpu_smi(device_index: int = 0) -> Optional[GpuDeviceInfo]:
    """Query Intel Arc / Data Center GPU via ``xpu-smi discovery --json``."""
    if not shutil.which("xpu-smi"):
        return None
    try:
        out = subprocess.check_output(
            ["xpu-smi", "discovery", "--json"],
            text=True,
            stderr=subprocess.STDOUT,
            timeout=4,
        )
    except Exception:
        return None
    return _parse_xpu_smi_json(out, device_index=device_index)


def _get_xpu_gpu_count() -> int:
    if not shutil.which("xpu-smi"):
        return 0
    try:
        out = subprocess.check_output(
            ["xpu-smi", "discovery", "--json"],
            text=True,
            stderr=subprocess.STDOUT,
            timeout=4,
        )
        data = json.loads(out)
        devs = data.get("device_list") if isinstance(data, dict) else None
        return len(devs) if isinstance(devs, list) else 0
    except Exception:
        return 0


def _parse_reg_vram_bytes(val: Any) -> int:
    if isinstance(val, int) and val > 0:
        return val
    if isinstance(val, (bytes, bytearray)) and val:
        return int.from_bytes(val, byteorder="little", signed=False)
    return 0


def _list_windows_wddm_adapters() -> list[dict[str, Any]]:
    """Enumerate physical Windows display adapters (>=256 MiB VRAM) via Registry."""
    if sys.platform != "win32":
        return []
    try:
        import winreg
    except ImportError:
        return []

    base = r"SYSTEM\ControlSet001\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
    adapters: list[dict[str, Any]] = []
    try:
        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, base)
    except OSError:
        return []

    try:
        idx = 0
        while True:
            try:
                sub = winreg.EnumKey(key, idx)
                idx += 1
            except OSError:
                break
            if not sub.isdigit():
                continue
            try:
                sk = winreg.OpenKey(key, sub)
            except OSError:
                continue
            try:
                try:
                    desc = str(winreg.QueryValueEx(sk, "DriverDesc")[0]).strip()
                except OSError:
                    continue
                low = desc.lower()
                if any(kw in low for kw in _VIRTUAL_DISPLAY_KEYWORDS):
                    continue
                vram_b = 0
                for val_name in ("HardwareInformation.qwMemorySize", "HardwareInformation.MemorySize"):
                    try:
                        vram_b = _parse_reg_vram_bytes(winreg.QueryValueEx(sk, val_name)[0])
                        if vram_b > 0:
                            break
                    except OSError:
                        continue
                if vram_b < 256 * 1024 * 1024:
                    continue
                drv_ver = "WDDM"
                try:
                    drv_ver = str(winreg.QueryValueEx(sk, "DriverVersion")[0]).strip() or "WDDM"
                except OSError:
                    pass
                adapters.append(
                    {
                        "name": desc,
                        "total_mb": round(vram_b / (1024.0 * 1024.0), 1),
                        "driver_version": drv_ver,
                    }
                )
            finally:
                winreg.CloseKey(sk)
    finally:
        winreg.CloseKey(key)
    return adapters


def _get_gpu_info_windows_wmi(device_index: int = 0) -> Optional[GpuDeviceInfo]:
    """Query non-NVIDIA Windows WDDM GPUs (AMD Radeon / Intel Arc) using Registry + PDH."""
    adapters = _list_windows_wddm_adapters()
    if device_index < 0 or device_index >= len(adapters):
        return None
    adapter = adapters[device_index]
    total_mb = float(adapter["total_mb"])
    used_mb = 0.0
    try:
        proc_map = get_windows_process_vram(phys_index=device_index)
        used_mb = round(min(total_mb, sum(ded for ded, _ in proc_map.values())), 1)
    except Exception:
        used_mb = 0.0
    free_mb = round(max(0.0, total_mb - used_mb), 1)
    return GpuDeviceInfo(
        index=device_index,
        name=str(adapter["name"]),
        total_mb=total_mb,
        used_mb=used_mb,
        free_mb=free_mb,
        driver_model="WDDM",
        driver_version=str(adapter.get("driver_version") or "WDDM"),
    )


def get_apple_silicon_gpu_info() -> Optional[GpuDeviceInfo]:
    """Return Apple Silicon Unified Memory GPU telemetry on macOS."""
    if sys.platform != "darwin":
        return None
    try:
        chip = "Apple Silicon"
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=2,
            ).strip()
            if out:
                chip = out
        except Exception:
            pass
        vm = psutil.virtual_memory()
        mib = 1024.0 * 1024.0
        # macOS typically allows ~75% of Unified Memory for wired GPU allocations
        gpu_total_mb = round((vm.total * 0.75) / mib, 1)
        gpu_free_mb = round(min(gpu_total_mb, (vm.available * 0.75) / mib), 1)
        gpu_used_mb = round(max(0.0, gpu_total_mb - gpu_free_mb), 1)
        return GpuDeviceInfo(
            index=0,
            name=f"{chip} (Unified GPU)",
            total_mb=gpu_total_mb,
            used_mb=gpu_used_mb,
            free_mb=gpu_free_mb,
            driver_model="Apple Unified Memory",
            driver_version="macOS Metal",
        )
    except Exception:
        return None


def _cpu_only_gpu_info(device_index: int = 0) -> GpuDeviceInfo:
    return GpuDeviceInfo(
        index=device_index,
        name="No GPU detected (CPU-only)",
        total_mb=0.0,
        used_mb=0.0,
        free_mb=0.0,
        driver_model="CPU",
        driver_version="N/A",
    )


def get_gpu_info(device_index: int = 0) -> GpuDeviceInfo:
    """Query GPU stats via NVML -> nvidia-smi -> ROCm -> Intel XPU -> Apple Silicon -> Windows WDDM -> CPU."""
    phys_index = resolve_physical_device_index(device_index)
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(phys_index)
            raw_name = pynvml.nvmlDeviceGetName(handle)
            name = raw_name.decode("utf-8") if isinstance(raw_name, bytes) else str(raw_name)
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            mib = 1024.0 * 1024.0

            util_pct = None
            try:
                util_pct = float(pynvml.nvmlDeviceGetUtilizationRates(handle).gpu)
            except Exception:
                pass

            temp_c = None
            try:
                temp_c = float(
                    pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
                )
            except Exception:
                pass

            power_w = None
            try:
                power_w = round(pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0, 1)
            except Exception:
                pass

            limit_w = None
            try:
                limit_w = round(pynvml.nvmlDeviceGetEnforcedPowerLimit(handle) / 1000.0, 1)
            except Exception:
                pass

            driver_model = "Linux"
            if sys.platform == "win32":
                try:
                    mode = pynvml.nvmlDeviceGetCurrentDriverModel(handle)
                    driver_model = "WDDM" if mode == pynvml.NVML_DRIVER_WDDM else "TCC"
                except Exception:
                    driver_model = "WDDM"

            raw_drv = pynvml.nvmlSystemGetDriverVersion()
            drv_ver = raw_drv.decode("utf-8") if isinstance(raw_drv, bytes) else str(raw_drv)

            return GpuDeviceInfo(
                index=device_index,
                name=name,
                total_mb=round(mem.total / mib, 1),
                used_mb=round(mem.used / mib, 1),
                free_mb=round(mem.free / mib, 1),
                utilization_pct=util_pct,
                temperature_c=temp_c,
                power_draw_w=power_w,
                power_limit_w=limit_w,
                driver_model=driver_model,
                driver_version=drv_ver,
            )
        finally:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass
    except Exception:
        try:
            return _get_gpu_info_nvidia_smi(phys_index)
        except Exception:
            for getter in (
                lambda: _get_gpu_info_rocm_smi(phys_index),
                lambda: _get_gpu_info_xpu_smi(phys_index),
                lambda: get_apple_silicon_gpu_info() if device_index == 0 else None,
                lambda: _get_gpu_info_windows_wmi(device_index),
            ):
                res = getter()
                if res is not None:
                    return res
            return _cpu_only_gpu_info(device_index)


def _query_pdh_counters(counter_paths: list[str]) -> list[list[tuple[str, int]]]:
    """Query multiple Windows PDH English counters in ONE query/collect cycle."""
    empty: list[list[tuple[str, int]]] = [[] for _ in counter_paths]
    if sys.platform != "win32" or not counter_paths:
        return empty

    import ctypes
    import ctypes.wintypes as wt

    class PDH_FMT_COUNTERVALUE(ctypes.Structure):
        _fields_ = [("CStatus", wt.DWORD), ("largeValue", ctypes.c_longlong)]

    class PDH_FMT_COUNTERVALUE_ITEM_W(ctypes.Structure):
        _fields_ = [("szName", wt.LPWSTR), ("FmtValue", PDH_FMT_COUNTERVALUE)]

    pdh = ctypes.windll.pdh
    query = ctypes.c_void_p()
    if pdh.PdhOpenQueryW(None, 0, ctypes.byref(query)) != 0:
        return empty

    try:
        handles: list[Optional[ctypes.c_void_p]] = []
        for path in counter_paths:
            cnt = ctypes.c_void_p()
            if pdh.PdhAddEnglishCounterW(query, path, 0, ctypes.byref(cnt)) == 0:
                handles.append(cnt)
            else:
                handles.append(None)

        if not any(h is not None for h in handles):
            return empty
        if pdh.PdhCollectQueryData(query) != 0:
            return empty

        out: list[list[tuple[str, int]]] = []
        for cnt in handles:
            if cnt is None:
                out.append([])
                continue
            buf_size = wt.DWORD(0)
            item_count = wt.DWORD(0)
            status = pdh.PdhGetFormattedCounterArrayW(
                cnt, _PDH_FMT_LARGE, ctypes.byref(buf_size), ctypes.byref(item_count), None
            )
            if (status & 0xFFFFFFFF) != _PDH_MORE_DATA or buf_size.value == 0:
                out.append([])
                continue
            buf = ctypes.create_string_buffer(buf_size.value)
            status = pdh.PdhGetFormattedCounterArrayW(
                cnt, _PDH_FMT_LARGE, ctypes.byref(buf_size), ctypes.byref(item_count), buf
            )
            if (status & 0xFFFFFFFF) != 0:
                out.append([])
                continue
            arr = ctypes.cast(buf, ctypes.POINTER(PDH_FMT_COUNTERVALUE_ITEM_W))
            items: list[tuple[str, int]] = []
            for i in range(item_count.value):
                item = arr[i]
                if item.szName and item.FmtValue.CStatus in (0, 1):
                    items.append((item.szName, int(item.FmtValue.largeValue)))
            out.append(items)
        return out
    finally:
        pdh.PdhCloseQuery(query)


def _query_pdh_counter(counter_path: str) -> list[tuple[str, int]]:
    """Query a Windows PDH English counter array safely and return ``(instance, value)`` pairs."""
    return _query_pdh_counters([counter_path])[0]


def _aggregate_pdh_samples(
    dedicated_samples: list[tuple[str, int]],
    shared_samples: list[tuple[str, int]],
    phys_index: int = 0,
) -> dict[int, tuple[float, float]]:
    """Aggregate raw PDH byte samples by PID into ``(dedicated_mb, shared_mb)``."""
    mib = 1024.0 * 1024.0
    parsed_ded: list[tuple[int, int, int]] = []
    parsed_shr: list[tuple[int, int, int]] = []

    for inst, val in dedicated_samples:
        parsed = parse_pdh_instance_name(inst)
        if parsed and val > 0:
            parsed_ded.append((parsed[0], parsed[1], val))

    for inst, val in shared_samples:
        parsed = parse_pdh_instance_name(inst)
        if parsed and val > 0:
            parsed_shr.append((parsed[0], parsed[1], val))

    has_target_phys = phys_index > 0 or any(phys == phys_index for _, phys, _ in parsed_ded + parsed_shr)

    totals: dict[int, list[int]] = {}
    for pid, phys, val in parsed_ded:
        if has_target_phys and phys != phys_index:
            continue
        totals.setdefault(pid, [0, 0])[0] += val

    for pid, phys, val in parsed_shr:
        if has_target_phys and phys != phys_index:
            continue
        totals.setdefault(pid, [0, 0])[1] += val

    return {
        pid: (round(vals[0] / mib, 1), round(vals[1] / mib, 1))
        for pid, vals in totals.items()
    }


def get_windows_process_vram(phys_index: int = 0) -> dict[int, tuple[float, float]]:
    """Return ``{pid: (dedicated_mb, shared_mb)}`` using native Windows PDH counters."""
    dedicated, shared = _query_pdh_counters(
        [
            r"\GPU Process Memory(*)\Dedicated Usage",
            r"\GPU Process Memory(*)\Shared Usage",
        ]
    )
    return _aggregate_pdh_samples(dedicated, shared, phys_index=phys_index)


def get_current_process_shared_vram_mb(device_index: int = 0) -> float:
    """Measure the current Python process's WDDM Shared GPU Memory usage in MiB."""
    if sys.platform != "win32":
        return 0.0
    pid = os.getpid()
    shared = _query_pdh_counter(r"\GPU Process Memory(*)\Shared Usage")
    aggregated = _aggregate_pdh_samples([], shared, phys_index=device_index)
    if pid not in aggregated:
        return 0.0
    return aggregated[pid][1]


def _get_linux_process_vram(device_index: int = 0) -> dict[int, tuple[float, float]]:
    """Return ``{pid: (dedicated_mb, 0.0)}`` on Linux via NVML."""
    phys_index = resolve_physical_device_index(device_index)
    mib = 1024.0 * 1024.0
    totals: dict[int, float] = {}
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(phys_index)
            for fn_name in (
                "nvmlDeviceGetComputeRunningProcesses",
                "nvmlDeviceGetGraphicsRunningProcesses",
            ):
                fn = getattr(pynvml, fn_name, None)
                if fn is None:
                    continue
                try:
                    for proc in fn(handle):
                        used = getattr(proc, "usedGpuMemory", None)
                        if used is None or used > (1 << 60):
                            continue
                        totals[proc.pid] = max(totals.get(proc.pid, 0.0), round(used / mib, 1))
                except Exception:
                    continue
        finally:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass
    except Exception:
        pass
    return {pid: (mb, 0.0) for pid, mb in totals.items()}


def is_suspected_zombie(
    category: str,
    dedicated_mb: float,
    status: str = "",
    cmdline: str = "",
    cpu_pct: Optional[float] = None,
    gpu_utilization_pct: Optional[float] = None,
) -> bool:
    """Heuristic detector for idle/hung compute processes holding server VRAM."""
    st = status.lower()
    if st == "zombie":
        return True
    # Windows UWP background system apps report status=='stopped' with tiny VRAM; ignore them.
    if category == "system_essential" or dedicated_mb < 200.0:
        return False
    if st == "stopped":
        return True
    if category == "ai_compute" and gpu_utilization_pct is not None and gpu_utilization_pct <= 2.0:
        lower_cmd = cmdline.lower()
        if "ipykernel" in lower_cmd or "jupyter" in lower_cmd or (cpu_pct is not None and cpu_pct == 0.0):
            return True
    return False


def get_gpu_count() -> int:
    """Return visible GPU count across NVML, AMD ROCm, Intel XPU, Apple Silicon, or Windows WDDM."""
    raw_cvd = (os.environ.get("CUDA_VISIBLE_DEVICES") or os.environ.get("HIP_VISIBLE_DEVICES") or "").strip()
    if raw_cvd.lower() in ("none", "-1"):
        return 0
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            nvml_count = int(pynvml.nvmlDeviceGetCount())
        finally:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass
        if raw_cvd:
            parts = [p.strip() for p in raw_cvd.split(",") if p.strip()]
            if parts:
                return min(nvml_count, len(parts))
        return nvml_count
    except Exception:
        pass

    rocm_cnt = _get_rocm_gpu_count()
    if rocm_cnt > 0:
        return rocm_cnt
    xpu_cnt = _get_xpu_gpu_count()
    if xpu_cnt > 0:
        return xpu_cnt
    if get_apple_silicon_gpu_info() is not None:
        return 1
    wddm_cnt = len(_list_windows_wddm_adapters())
    if wddm_cnt > 0:
        return wddm_cnt
    return 0


def get_throttle_reasons(device_index: int = 0) -> list[str]:
    """Decode active hardware/software clock throttling flags via NVML."""
    phys_index = resolve_physical_device_index(device_index)
    reasons: list[str] = []
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(phys_index)
            mask = pynvml.nvmlDeviceGetCurrentClocksThrottleReasons(handle)
        finally:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass

        flag_map = [
            ("nvmlClocksThrottleReasonHwThermalSlowdown", "HW_THERMAL_SLOWDOWN"),
            ("nvmlClocksThrottleReasonHwSlowdown", "HW_THERMAL_SLOWDOWN"),
            ("nvmlClocksThrottleReasonSwThermalSlowdown", "SW_THERMAL_SLOWDOWN"),
            ("nvmlClocksThrottleReasonSwPowerCap", "SW_POWER_CAP"),
            ("nvmlClocksThrottleReasonHwPowerBrakeSlowdown", "HW_POWER_BRAKE"),
        ]
        for attr, tag in flag_map:
            bit = getattr(pynvml, attr, 0)
            if bit and (mask & bit) and tag not in reasons:
                reasons.append(tag)
    except Exception:
        pass
    return reasons


def get_process_vram(
    device_index: int = 0,
    min_mb: float = 1.0,
    gpu_utilization_pct: Optional[float] = None,
) -> list[ProcessVramInfo]:
    """List GPU-consuming processes sorted by dedicated VRAM descending."""
    if sys.platform == "win32":
        raw = get_windows_process_vram(phys_index=resolve_physical_device_index(device_index))
    elif sys.platform == "darwin":
        raw = {}
    else:
        raw = _get_linux_process_vram(device_index=device_index)

    items: list[ProcessVramInfo] = []
    for pid, (ded_mb, shr_mb) in raw.items():
        if ded_mb < min_mb and shr_mb < max(5.0, min_mb):
            continue
        name = f"pid-{pid}"
        exe = ""
        username = ""
        cmdline = ""
        cpu_pct: Optional[float] = None
        status = ""
        try:
            proc = psutil.Process(pid)
            name = proc.name()
            try:
                exe = proc.exe()
            except (psutil.AccessDenied, psutil.NoSuchProcess, psutil.ZombieProcess):
                exe = ""
            try:
                username = proc.username()
                if "\\" in username:
                    username = username.split("\\", 1)[-1]
            except (psutil.AccessDenied, psutil.NoSuchProcess, psutil.ZombieProcess):
                username = ""
            try:
                cmd_parts = proc.cmdline()
                if cmd_parts:
                    joined = " ".join(cmd_parts)
                    cmdline = joined if len(joined) <= 80 else joined[:77] + "..."
            except (psutil.AccessDenied, psutil.NoSuchProcess, psutil.ZombieProcess):
                cmdline = ""
            try:
                status = proc.status()
            except (psutil.AccessDenied, psutil.NoSuchProcess, psutil.ZombieProcess):
                status = ""
            try:
                cpu_pct = round(float(proc.cpu_percent(interval=None)), 1)
            except (psutil.AccessDenied, psutil.NoSuchProcess, psutil.ZombieProcess):
                cpu_pct = None
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            pass

        category, hint, reclaimable = classify_process(name, exe)
        zombie = is_suspected_zombie(
            category=category,
            dedicated_mb=ded_mb,
            status=status,
            cmdline=cmdline,
            cpu_pct=cpu_pct,
            gpu_utilization_pct=gpu_utilization_pct,
        )
        if zombie:
            hint = f"Suspected idle/zombie compute holding {ded_mb:.0f} MB ({cmdline or name})"

        items.append(
            ProcessVramInfo(
                pid=pid,
                name=name,
                dedicated_mb=ded_mb,
                shared_mb=shr_mb,
                category=category,
                hint=hint,
                reclaimable=reclaimable,
                exe=exe,
                username=username,
                cmdline=cmdline,
                cpu_pct=cpu_pct,
                status=status,
                suspected_zombie=zombie,
            )
        )

    items.sort(key=lambda p: (p.dedicated_mb, p.shared_mb), reverse=True)
    return items


def cap_reclaimable_mb(raw_mb: float, device_used_mb: float) -> float:
    """Clamp estimated reclaimable VRAM to actual physical GPU used VRAM when known."""
    if device_used_mb > 0.0:
        return round(min(max(0.0, raw_mb), device_used_mb), 1)
    return round(max(0.0, raw_mb), 1)


def build_scan_tips(device: GpuDeviceInfo, processes: list[ProcessVramInfo]) -> list[str]:
    """Generate concise, hardware-aware tips from the current VRAM scan."""
    tips: list[str] = []
    zombies = [p for p in processes if p.suspected_zombie]
    if zombies:
        z_str = ", ".join(f"PID {p.pid} ({p.dedicated_mb:.0f} MB)" for p in zombies[:3])
        tips.append(
            f"Suspected idle/zombie compute process holding VRAM: {z_str}. Verify before killing."
        )

    reclaim_high = [p for p in processes if p.category == "reclaimable_high"]
    reclaim_app = [p for p in processes if p.category == "reclaimable_app"]

    total_h = 0.0
    if reclaim_high:
        names = ", ".join(sorted({p.name for p in reclaim_high})[:4])
        total_h = cap_reclaimable_mb(sum(p.dedicated_mb for p in reclaim_high), device.used_mb)
        tips.append(
            f"High-priority VRAM assassins detected ({names}, {total_h:.0f} MB direct); "
            "pausing Wallpaper Engine / overlays also drops dwm.exe overhead."
        )

    if reclaim_app:
        raw_a = sum(p.dedicated_mb for p in reclaim_app)
        app_cap = max(0.0, device.used_mb - total_h) if device.used_mb > 0.0 else 0.0
        total_a = cap_reclaimable_mb(raw_a, app_cap) if device.used_mb > 0.0 else round(raw_a, 1)
        if total_a >= 100.0:
            names = ", ".join(sorted({p.name for p in reclaim_app})[:4])
            tips.append(
                f"Close/minimize GPU-accelerated desktop apps ({names}) to reclaim ~{total_a:.0f} MB."
            )

    spilled = [p for p in processes if p.shared_mb >= 256.0 and p.category == "ai_compute"]
    if spilled:
        tips.append(
            "Active Python process is spilling into WDDM Shared GPU Memory (system RAM), "
            "which silently degrades training throughput; reduce batch size or enable AMP."
        )

    if device.utilization_pct is not None and device.utilization_pct >= 20.0 and not any(
        p.category == "ai_compute" for p in processes
    ):
        tips.append(
            f"Idle GPU utilization is {device.utilization_pct:.0f}% without an active compute job "
            "(likely animated wallpaper or browser video/WebGL)."
        )

    if not tips:
        tips.append("Background VRAM looks clean for training.")
    return tips


def scan_gpu(device_index: int = 0) -> ScanReport:
    """Run full GPU health & per-process VRAM attribution scan."""
    count = get_gpu_count()
    if device_index < 0 or (count > 0 and device_index >= count) or (count == 0 and device_index > 0):
        if count > 0:
            raise ValueError(f"GPU {device_index} not found (available indices: 0..{count - 1}).")
        raise ValueError(f"GPU {device_index} not found (no discrete GPU detected; only device 0 fallback is available).")
    device = get_gpu_info(device_index=device_index)
    processes = get_process_vram(
        device_index=device_index,
        gpu_utilization_pct=device.utilization_pct,
    )
    reclaimable_mb = cap_reclaimable_mb(
        sum(p.dedicated_mb for p in processes if p.reclaimable), device.used_mb
    )
    reclaimable_high_mb = cap_reclaimable_mb(
        sum(p.dedicated_mb for p in processes if p.category == "reclaimable_high"), device.used_mb
    )
    total_shared_mb = round(sum(p.shared_mb for p in processes), 1)
    tips = build_scan_tips(device, processes)

    return ScanReport(
        device=device,
        processes=processes,
        reclaimable_mb=reclaimable_mb,
        reclaimable_high_mb=reclaimable_high_mb,
        total_shared_mb=total_shared_mb,
        tips=tips,
    )


def scan_all_gpus() -> list[ScanReport]:
    """Scan all visible GPUs on a local workstation or multi-GPU server."""
    count = get_gpu_count()
    if count <= 0:
        return [scan_gpu(device_index=0)]
    return [scan_gpu(device_index=i) for i in range(count)]
