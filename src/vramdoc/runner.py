"""Zero-invasion command wrapper & OOM Post-Mortem runner (`vramdoc run` / `vramdoc boost`)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

from vramdoc.booster import CleanReport, boost_context
from vramdoc.scanner import get_throttle_reasons, get_windows_process_vram
from vramdoc.watcher import _read_nvml_sample


@dataclass
class RunReport:
    """Telemetry and optional OOM post-mortem collected around a user command."""

    command: list[str]
    exit_code: int
    duration_s: float
    peak_vram_mb: float
    avg_gpu_util: float
    max_temp_c: Optional[float]
    max_shared_spill_mb: float
    throttles: dict[str, int] = field(default_factory=dict)
    oom_report: Optional[dict[str, Any]] = None
    boost_report: Optional[CleanReport] = None

    def to_dict(self) -> dict:
        data = asdict(self)
        if self.boost_report is not None:
            data["boost_report"] = self.boost_report.to_dict()
        return data


def normalize_command(command: list[str]) -> list[str]:
    """Auto-prepend ``sys.executable`` when the user passes a ``.py`` script directly."""
    if not command:
        raise ValueError("No command provided.")
    cmd = list(command)
    if cmd[0].lower().endswith(".py"):
        cmd.insert(0, sys.executable)
    return cmd


def run_monitored(
    command: list[str],
    device_index: int = 0,
    boost: bool = False,
) -> RunReport:
    """Run ``command`` with zero-invasion PyTorch OOM coroner hook and live GPU telemetry."""
    resolved_cmd = normalize_command(command)

    hook_dir = str(Path(__file__).resolve().parent / "_hook_site")
    fd, report_path = tempfile.mkstemp(prefix="vramdoc_oom_", suffix=".json")
    os.close(fd)
    try:
        os.remove(report_path)
    except OSError:
        pass

    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{hook_dir}{os.pathsep}{existing_pp}" if existing_pp else hook_dir
    env["VRAMDOC_HOOK_ACTIVE"] = "1"
    env["VRAMDOC_REPORT_PATH"] = report_path

    stop_event = threading.Event()
    stats = {
        "peak_vram": 0.0,
        "utils": [],
        "max_temp": None,
        "max_shared": 0.0,
        "throttles": {},
    }

    with boost_context(device_index=device_index, enabled=boost) as boost_rep:
        t0 = time.perf_counter()
        proc = subprocess.Popen(resolved_cmd, env=env)

        def _monitor_loop() -> None:
            while not stop_event.is_set():
                try:
                    gpu_util, _mem_u, used_mb, temp_c, _pwr, _clk = _read_nvml_sample(device_index)
                    stats["peak_vram"] = max(stats["peak_vram"], used_mb)
                    stats["utils"].append(gpu_util)
                    if temp_c is not None:
                        stats["max_temp"] = temp_c if stats["max_temp"] is None else max(stats["max_temp"], temp_c)
                    for reason in get_throttle_reasons(device_index):
                        stats["throttles"][reason] = stats["throttles"].get(reason, 0) + 1
                    if sys.platform == "win32":
                        vmap = get_windows_process_vram(phys_index=device_index)
                        if proc.pid in vmap:
                            stats["max_shared"] = max(stats["max_shared"], vmap[proc.pid][1])
                except Exception:
                    pass
                stop_event.wait(0.5)

        mon_thread = threading.Thread(target=_monitor_loop, daemon=True)
        mon_thread.start()
        try:
            exit_code = proc.wait()
        except KeyboardInterrupt:
            proc.terminate()
            exit_code = proc.wait()
        finally:
            stop_event.set()
            mon_thread.join(timeout=2.0)

        duration = round(time.perf_counter() - t0, 2)

    oom_data = None
    if Path(report_path).exists():
        try:
            oom_data = json.loads(Path(report_path).read_text(encoding="utf-8"))
        except Exception:
            oom_data = None
        finally:
            try:
                Path(report_path).unlink()
            except OSError:
                pass

    utils = stats["utils"]
    avg_util = round(sum(utils) / len(utils), 1) if utils else 0.0

    return RunReport(
        command=resolved_cmd,
        exit_code=exit_code,
        duration_s=duration,
        peak_vram_mb=round(stats["peak_vram"], 1),
        avg_gpu_util=avg_util,
        max_temp_c=stats["max_temp"],
        max_shared_spill_mb=round(stats["max_shared"], 1),
        throttles=stats["throttles"],
        oom_report=oom_data,
        boost_report=boost_rep,
    )
