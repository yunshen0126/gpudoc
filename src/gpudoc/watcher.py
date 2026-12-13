"""Live GPU & host slowdown detector (`gpudoc watch`).

Samples GPU utilization, memory controller usage, SM clocks, NVML hardware
throttle reasons, VRAM growth trend, and host CPU/noisy-neighbor contention
to pinpoint why a running desktop or Linux server job is slow or leaking memory.
"""

from __future__ import annotations

import sys
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Optional

import psutil

from gpudoc.scanner import get_gpu_info, get_process_vram, get_throttle_reasons, get_windows_process_vram


@dataclass
class WatchSample:
    """Single telemetry snapshot during ``gpudoc watch``."""

    t_sec: float
    gpu_util_pct: float
    mem_util_pct: float
    vram_used_mb: float
    temp_c: Optional[float]
    power_w: Optional[float]
    sm_clock_mhz: Optional[int]
    host_cpu_pct: float
    host_ram_pct: float
    throttle_reasons: list[str] = field(default_factory=list)
    pid_shared_mb: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class HostContender:
    """CPU-heavy process that may starve DataLoader workers on a shared host."""

    pid: int
    name: str
    username: str
    cpu_pct: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SlowdownFinding:
    """Diagnosed slowdown or leak finding from live telemetry."""

    severity: str  # CRITICAL | WARN | INFO | OK
    code: str
    title: str
    detail: str
    fix: str
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class WatchReport:
    """Aggregated telemetry and root-cause findings for ``gpudoc watch``."""

    device_index: int
    device_name: str
    duration_s: float
    sample_count: int
    watched_pid: Optional[int]
    avg_gpu_util: float
    min_gpu_util: float
    max_gpu_util: float
    low_util_ratio: float
    avg_mem_util: float
    avg_temp_c: Optional[float]
    max_temp_c: Optional[float]
    avg_sm_clock_mhz: Optional[float]
    avg_host_cpu_pct: float
    vram_start_mb: float
    vram_end_mb: float
    vram_delta_mb: float
    vram_monotonic_growth: bool
    max_pid_shared_mb: float
    throttle_counts: dict[str, int] = field(default_factory=dict)
    contenders: list[HostContender] = field(default_factory=list)
    findings: list[SlowdownFinding] = field(default_factory=list)
    samples: list[WatchSample] = field(default_factory=list)

    def to_dict(self, include_samples: bool = True) -> dict:
        data = asdict(self)
        if not include_samples:
            data.pop("samples", None)
        return data


def _read_nvml_sample(device_index: int) -> tuple[float, float, float, Optional[float], Optional[float], Optional[int]]:
    """Return ``(gpu_util, mem_util, used_mb, temp_c, power_w, sm_clock_mhz)``."""
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            used_mb = round(mem.used / (1024.0 * 1024.0), 1)
            temp_c = None
            power_w = None
            sm_clock = None
            try:
                temp_c = float(pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU))
            except Exception:
                pass
            try:
                power_w = round(pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0, 1)
            except Exception:
                pass
            try:
                sm_clock = int(pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM))
            except Exception:
                pass
            return (
                float(util.gpu),
                float(util.memory),
                used_mb,
                temp_c,
                power_w,
                sm_clock,
            )
        finally:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass
    except Exception:
        info = get_gpu_info(device_index=device_index)
        return (
            float(info.utilization_pct or 0.0),
            0.0,
            float(info.used_mb),
            info.temperature_c,
            info.power_draw_w,
            None,
        )


def _sample_host_contenders(watched_pid: Optional[int], top_k: int = 3) -> list[HostContender]:
    """Identify top CPU-consuming processes excluding the watched PID."""
    num_cpus = max(psutil.cpu_count(logical=True) or 1, 1)
    rows: list[HostContender] = []
    for proc in psutil.process_iter(["pid", "name", "username", "cpu_percent"]):
        try:
            pid = proc.info["pid"]
            if pid in (0, 4) or (watched_pid is not None and pid == watched_pid):
                continue
            name = (proc.info.get("name") or "").strip()
            if name.lower() in ("system idle process", "idle"):
                continue
            raw_cpu = float(proc.info.get("cpu_percent") or 0.0)
            norm_cpu = round(raw_cpu / num_cpus, 1)
            if norm_cpu < 5.0:
                continue
            user = proc.info.get("username") or ""
            if "\\" in user:
                user = user.split("\\", 1)[-1]
            rows.append(HostContender(pid=pid, name=name, username=user, cpu_pct=norm_cpu))
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
    rows.sort(key=lambda c: c.cpu_pct, reverse=True)
    return rows[:top_k]


def analyze_watch_samples(
    device_index: int,
    device_name: str,
    duration_s: float,
    watched_pid: Optional[int],
    samples: list[WatchSample],
    contenders: list[HostContender],
    has_compute_process: bool = True,
) -> WatchReport:
    """Compute telemetry aggregates and root-cause findings from collected samples."""
    if not samples:
        raise ValueError("Cannot analyze empty WatchSample list.")

    gpu_utils = [s.gpu_util_pct for s in samples]
    mem_utils = [s.mem_util_pct for s in samples]
    temps = [s.temp_c for s in samples if s.temp_c is not None]
    clocks = [s.sm_clock_mhz for s in samples if s.sm_clock_mhz is not None]
    host_cpus = [s.host_cpu_pct for s in samples]

    avg_gpu = round(sum(gpu_utils) / len(gpu_utils), 1)
    min_gpu = round(min(gpu_utils), 1)
    max_gpu = round(max(gpu_utils), 1)
    low_ratio = round(sum(1 for u in gpu_utils if u < 15.0) / len(gpu_utils), 2)
    avg_mem = round(sum(mem_utils) / len(mem_utils), 1)
    avg_temp = round(sum(temps) / len(temps), 1) if temps else None
    max_temp = round(max(temps), 1) if temps else None
    avg_clk = round(sum(clocks) / len(clocks), 0) if clocks else None
    avg_cpu = round(sum(host_cpus) / len(host_cpus), 1)

    vram_start = samples[0].vram_used_mb
    vram_end = samples[-1].vram_used_mb
    vram_delta = round(vram_end - vram_start, 1)
    max_shared = round(max((s.pid_shared_mb for s in samples), default=0.0), 1)

    increases = sum(1 for i in range(1, len(samples)) if samples[i].vram_used_mb > samples[i - 1].vram_used_mb)
    step_count = max(len(samples) - 1, 1)
    monotonic_growth = (increases / step_count >= 0.70) and (vram_delta >= 50.0)

    throttle_counts: dict[str, int] = {}
    for s in samples:
        for reason in s.throttle_reasons:
            throttle_counts[reason] = throttle_counts.get(reason, 0) + 1

    findings: list[SlowdownFinding] = []
    n = len(samples)

    thermal_hits = throttle_counts.get("HW_THERMAL_SLOWDOWN", 0) + throttle_counts.get("SW_THERMAL_SLOWDOWN", 0)
    if thermal_hits > 0 or (max_temp is not None and max_temp >= 83.0):
        findings.append(
            SlowdownFinding(
                severity="CRITICAL",
                code="THERMAL_THROTTLE",
                title="GPU thermal throttling detected",
                detail=f"Max temperature reached {max_temp or 'N/A'}C (throttle events: {thermal_hits}/{n} samples).",
                fix="Check server airflow/fan curve, clean dust, or cap power limit slightly to stabilize sustained clocks.",
                meta={"max_temp": max_temp or "N/A", "hits": thermal_hits, "n": n},
            )
        )

    pwr_hits = throttle_counts.get("SW_POWER_CAP", 0)
    if pwr_hits / n >= 0.50 and avg_gpu >= 70.0:
        findings.append(
            SlowdownFinding(
                severity="INFO",
                code="POWER_CAP",
                title="GPU running at TDP power limit",
                detail=f"SW_POWER_CAP active in {pwr_hits}/{n} samples while GPU util averaged {avg_gpu}%.",
                fix="Normal under heavy Tensor Core compute; switching FP32->BF16/FP16 yields higher throughput per watt.",
                meta={"hits": pwr_hits, "n": n, "avg_gpu": avg_gpu},
            )
        )

    if max_shared >= 128.0:
        findings.append(
            SlowdownFinding(
                severity="CRITICAL",
                code="WDDM_SHARED_SPILL",
                title=f"Target PID spilled {max_shared:.0f} MB into Windows Shared GPU Memory",
                detail="Overflowing dedicated VRAM into system RAM over PCIe causes severe step-time slowdowns.",
                fix="Lower batch size or run `gpudoc fit` to find safe physical VRAM boundaries.",
                meta={"max_shared": max_shared},
            )
        )

    if monotonic_growth:
        findings.append(
            SlowdownFinding(
                severity="WARN",
                code="VRAM_LEAK_TREND",
                title=f"Monotonic VRAM growth (+{vram_delta:.1f} MB over {duration_s:.1f}s)",
                detail="Allocated GPU memory climbed steadily across samples, matching graph retention or cache leak patterns.",
                fix="Verify loss logging uses `loss.item()`, wrap eval in `with torch.no_grad():`, and avoid keeping tensor refs in lists.",
                meta={"delta": vram_delta, "dur": duration_s},
            )
        )

    active_compute = (watched_pid is not None) or has_compute_process
    if active_compute and avg_gpu < 60.0 and low_ratio >= 0.30 and max_gpu >= 10.0:
        findings.append(
            SlowdownFinding(
                severity="WARN",
                code="GPU_STARVATION",
                title=f"GPU starved / sawtooth utilization (avg {avg_gpu}%, idle {low_ratio * 100:.0f}% of window)",
                detail="GPU is repeatedly waiting on CPU data loading, host-device syncs, or small-batch launches.",
                fix="Increase DataLoader `num_workers`, enable `pin_memory=True` & `persistent_workers=True`, and avoid per-step `.item()`/`.cpu()`.",
                meta={"avg_gpu": avg_gpu, "idle_pct": low_ratio * 100.0},
            )
        )

    if not active_compute:
        if max_gpu >= 15.0:
            findings.append(
                SlowdownFinding(
                    severity="INFO",
                    code="DESKTOP_GRAPHICS_ONLY",
                    title=f"No Python/AI compute process active (desktop/GUI GPU load avg {avg_gpu}%)",
                    detail=f"GPU activity (peak {max_gpu:.0f}%) comes from GUI/desktop apps rather than a training job.",
                    fix="Run `gpudoc scan` to inspect GUI consumers (e.g. Wallpaper Engine, browsers) before starting training.",
                    meta={"avg_gpu": avg_gpu, "max_gpu": max_gpu, "has_compute": False},
                )
            )
        else:
            findings.append(
                SlowdownFinding(
                    severity="INFO",
                    code="IDLE_GPU",
                    title="No active GPU compute load observed during watch window",
                    detail=f"Max GPU utilization was {max_gpu:.0f}% (VRAM in use: {vram_end:.0f} MB).",
                    fix="Run `gpudoc watch --pid <PID>` while a training script is active to diagnose runtime slowdowns.",
                    meta={"max_gpu": max_gpu, "vram_end": vram_end, "has_compute": False},
                )
            )
    elif max_gpu < 10.0 and avg_gpu < 5.0:
        findings.append(
            SlowdownFinding(
                severity="WARN",
                code="IDLE_GPU",
                title="Compute process detected, but GPU stayed nearly idle during watch window",
                detail=f"Max GPU utilization was {max_gpu:.0f}% (VRAM in use: {vram_end:.0f} MB).",
                fix="Script may be blocked in CPU preprocessing, disk I/O, or deadlocked DDP.",
                meta={"max_gpu": max_gpu, "vram_end": vram_end, "has_compute": True},
            )
        )

    if avg_cpu >= 85.0 and contenders:
        top_names = ", ".join(f"{c.name}({c.cpu_pct:.0f}%)" for c in contenders[:2])
        findings.append(
            SlowdownFinding(
                severity="WARN",
                code="HOST_CPU_CONTENTION",
                title=f"High host CPU load ({avg_cpu}%) with noisy neighbors",
                detail=f"Non-target host processes consuming heavy CPU: {top_names}.",
                fix="Reduce competing CPU jobs on this server or adjust `num_workers` / `OMP_NUM_THREADS`.",
                meta={"avg_cpu": avg_cpu, "names": top_names},
            )
        )

    if not findings or (avg_gpu >= 70.0 and not any(f.severity in ("CRITICAL", "WARN") for f in findings)):
        findings.append(
            SlowdownFinding(
                severity="OK",
                code="HEALTHY",
                title=f"GPU compute pipeline looks healthy (avg util {avg_gpu}%)",
                detail="No thermal throttling, memory leak trend, or severe GPU starvation detected.",
                fix="Keep monitoring or run `gpudoc fit` to verify precision/batch headroom.",
                meta={"avg_gpu": avg_gpu},
            )
        )

    return WatchReport(
        device_index=device_index,
        device_name=device_name,
        duration_s=round(duration_s, 2),
        sample_count=len(samples),
        watched_pid=watched_pid,
        avg_gpu_util=avg_gpu,
        min_gpu_util=min_gpu,
        max_gpu_util=max_gpu,
        low_util_ratio=low_ratio,
        avg_mem_util=avg_mem,
        avg_temp_c=avg_temp,
        max_temp_c=max_temp,
        avg_sm_clock_mhz=avg_clk,
        avg_host_cpu_pct=avg_cpu,
        vram_start_mb=round(vram_start, 1),
        vram_end_mb=round(vram_end, 1),
        vram_delta_mb=vram_delta,
        vram_monotonic_growth=monotonic_growth,
        max_pid_shared_mb=max_shared,
        throttle_counts=throttle_counts,
        contenders=contenders,
        findings=findings,
        samples=samples,
    )


def watch_gpu(
    device_index: int = 0,
    duration: float = 5.0,
    interval: float = 0.5,
    pid: Optional[int] = None,
    on_sample: Optional[Callable[[WatchSample, list[WatchSample]], None]] = None,
) -> WatchReport:
    """Monitor live GPU and host telemetry; ``duration == 0`` runs until Ctrl+C."""
    if float(duration) < 0.0:
        raise ValueError("duration must be >= 0 (use 0 for continuous mode).")
    if float(interval) <= 0.0:
        raise ValueError("interval must be > 0.")
    info = get_gpu_info(device_index=device_index)
    interval = max(0.1, float(interval))
    continuous = float(duration) == 0.0
    target_duration = 0.0 if continuous else max(interval, float(duration))

    # Prime psutil CPU counters before sampling loop (attrs=None avoids slow full as_dict!)
    psutil.cpu_percent(interval=None)
    for proc in psutil.process_iter():
        try:
            proc.cpu_percent(interval=None)
        except Exception:
            pass

    samples: list[WatchSample] = []
    t_start = time.perf_counter()
    next_tick = t_start

    try:
        while True:
            now = time.perf_counter()
            elapsed = now - t_start
            gpu_util, mem_util, used_mb, temp_c, power_w, sm_clk = _read_nvml_sample(device_index)
            throttles = get_throttle_reasons(device_index=device_index)
            host_cpu = float(psutil.cpu_percent(interval=None))
            host_ram = float(psutil.virtual_memory().percent)

            pid_shared = 0.0
            if pid is not None and sys.platform == "win32":
                vram_map = get_windows_process_vram(phys_index=device_index)
                if pid in vram_map:
                    pid_shared = vram_map[pid][1]

            sample = WatchSample(
                t_sec=round(elapsed, 2),
                gpu_util_pct=gpu_util,
                mem_util_pct=mem_util,
                vram_used_mb=used_mb,
                temp_c=temp_c,
                power_w=power_w,
                sm_clock_mhz=sm_clk,
                host_cpu_pct=round(host_cpu, 1),
                host_ram_pct=round(host_ram, 1),
                throttle_reasons=throttles,
                pid_shared_mb=pid_shared,
            )
            samples.append(sample)
            if on_sample is not None:
                on_sample(sample, samples)

            if not continuous and elapsed + interval * 0.5 >= target_duration:
                break
            next_tick += interval
            sleep_s = next_tick - time.perf_counter()
            if sleep_s > 0:
                time.sleep(sleep_s)
    except KeyboardInterrupt:
        pass

    contenders = _sample_host_contenders(watched_pid=pid, top_k=3)
    procs = get_process_vram(device_index=device_index)
    has_compute = any(p.category == "ai_compute" and p.dedicated_mb >= 50.0 for p in procs)
    actual_dur = max(time.perf_counter() - t_start, samples[-1].t_sec if samples else 0.1)
    return analyze_watch_samples(
        device_index=device_index,
        device_name=info.name,
        duration_s=actual_dur,
        watched_pid=pid,
        samples=samples,
        contenders=contenders,
        has_compute_process=has_compute,
    )
