"""Overnight Anti-OOM Airbag & Webhook Alerts (`gpudoc shield`)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

from gpudoc.booster import control_wallpaper_engine, find_wallpaper_engine_exe, unload_ollama_models
from gpudoc.runner import normalize_command
from gpudoc.scanner import get_gpu_info, get_windows_process_vram
from gpudoc.watcher import _read_nvml_sample


@dataclass
class ShieldEvent:
    t_s: float
    kind: str
    message: str
    reclaimed_mb: float = 0.0


@dataclass
class ShieldReport:
    command: list[str]
    exit_code: int
    duration_s: float
    peak_vram_mb: float
    max_temp_c: Optional[float]
    max_shared_spill_mb: float
    interventions: int = 0
    events: list[ShieldEvent] = field(default_factory=list)
    dump_path: Optional[str] = None
    webhook_status: Optional[str] = None
    oom_report: Optional[dict[str, Any]] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "command": self.command,
            "exit_code": self.exit_code,
            "duration_s": self.duration_s,
            "peak_vram_mb": self.peak_vram_mb,
            "max_temp_c": self.max_temp_c,
            "max_shared_spill_mb": self.max_shared_spill_mb,
            "interventions": self.interventions,
            "events": [asdict(e) for e in self.events],
            "dump_path": self.dump_path,
            "webhook_status": self.webhook_status,
            "oom_report": self.oom_report,
        }


def detect_webhook_provider(url: str) -> str:
    low = (url or "").lower()
    if "feishu.cn" in low or "larksuite.com" in low:
        return "feishu"
    if "oapi.dingtalk.com" in low:
        return "dingtalk"
    if "qyapi.weixin.qq.com" in low:
        return "wecom"
    if "discord.com/api/webhooks" in low or "discordapp.com/api/webhooks" in low:
        return "discord"
    if "hooks.slack.com" in low:
        return "slack"
    return "generic"


def build_webhook_payload(url: str, title: str, message: str, event_type: str = "summary") -> dict[str, Any]:
    provider = detect_webhook_provider(url)
    full_text = f"[{title}]\n{message}" if title else message
    if provider == "feishu":
        return {"msg_type": "text", "content": {"text": full_text}}
    if provider in ("dingtalk", "wecom"):
        return {"msgtype": "text", "text": {"content": full_text}}
    if provider == "discord":
        return {"content": full_text[:1900]}
    if provider == "slack":
        return {"text": full_text}
    return {"event": event_type, "title": title, "message": message}


def send_webhook_notification(
    url: str,
    title: str,
    message: str,
    event_type: str = "summary",
    timeout_s: float = 5.0,
) -> tuple[bool, str]:
    """Send zero-dependency JSON webhook to Feishu, DingTalk, WeCom, Discord, Slack, or generic URL."""
    if not url:
        return False, "skipped"
    payload = build_webhook_payload(url, title, message, event_type=event_type)
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json; charset=utf-8", "User-Agent": "gpudoc/2.0"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            status = getattr(resp, "status", 200)
            return 200 <= int(status) < 300, f"HTTP {status}"
    except urllib.error.HTTPError as exc:
        return False, f"HTTP {exc.code}"
    except Exception as exc:
        return False, str(exc)[:120]


def run_shielded(
    command: list[str],
    panic_mb: float = 512.0,
    warn_temp_c: float = 84.0,
    webhook_url: Optional[str] = None,
    dump_dir: Optional[str] = None,
    device_index: int = 0,
    poll_interval_s: float = 1.0,
    lang: str = "en",
) -> ShieldReport:
    """Run ``command`` inside an active VRAM airbag with OOM/spill emergency cleanup & alerts."""
    resolved_cmd = normalize_command(command)
    gpu_info = get_gpu_info(device_index=device_index)

    hook_dir = str(Path(__file__).resolve().parent / "_hook_site")
    fd, report_path = tempfile.mkstemp(prefix="gpudoc_shield_oom_", suffix=".json")
    os.close(fd)
    try:
        os.remove(report_path)
    except OSError:
        pass

    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{hook_dir}{os.pathsep}{existing_pp}" if existing_pp else hook_dir
    env["GPUDOC_HOOK_ACTIVE"] = "1"
    env["GPUDOC_REPORT_PATH"] = report_path
    if "PYTORCH_CUDA_ALLOC_CONF" not in env:
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    events: list[ShieldEvent] = []
    stop_event = threading.Event()
    stats: dict[str, Any] = {
        "peak_vram": 0.0,
        "max_temp": None,
        "max_shared": 0.0,
        "interventions": 0,
    }
    wallpaper_exe = find_wallpaper_engine_exe() if sys.platform == "win32" else None
    paused_wallpaper = False

    t0 = time.perf_counter()
    proc = subprocess.Popen(resolved_cmd, env=env)

    def _shield_loop() -> None:
        nonlocal paused_wallpaper
        last_cleanup_t = -999.0
        last_temp_t = -999.0

        while not stop_event.is_set():
            now_elapsed = time.perf_counter() - t0
            try:
                _util, _mem_u, used_mb, temp_c, _pwr, _clk = _read_nvml_sample(device_index)
                stats["peak_vram"] = max(stats["peak_vram"], used_mb)
                if temp_c is not None:
                    stats["max_temp"] = temp_c if stats["max_temp"] is None else max(stats["max_temp"], temp_c)

                shared_mb = 0.0
                if sys.platform == "win32":
                    vmap = get_windows_process_vram(phys_index=device_index)
                    if proc.pid in vmap:
                        shared_mb = float(vmap[proc.pid][1])
                        stats["max_shared"] = max(stats["max_shared"], shared_mb)

                total_mb = float(gpu_info.total_mb)
                free_mb = max(0.0, total_mb - used_mb) if total_mb > 0 else 99999.0
                panic_hit = (total_mb > 0 and free_mb < panic_mb) or (shared_mb > 128.0)

                if panic_hit and (now_elapsed - last_cleanup_t) >= 30.0:
                    last_cleanup_t = now_elapsed
                    stats["interventions"] += 1
                    actions = unload_ollama_models(dry_run=False)
                    if wallpaper_exe and not paused_wallpaper:
                        wp_act = control_wallpaper_engine("pause", exe=wallpaper_exe, dry_run=False)
                        if wp_act is not None:
                            actions.append(wp_act)
                            paused_wallpaper = True
                    events.append(
                        ShieldEvent(
                            t_s=round(now_elapsed, 2),
                            kind="EMERGENCY_CLEANUP",
                            message=(
                                f"Low VRAM headroom ({free_mb:.0f} MiB free, spill {shared_mb:.0f} MiB); "
                                f"ran {len(actions)} cleanup action(s)."
                            ),
                        )
                    )

                if temp_c is not None and temp_c >= warn_temp_c and (now_elapsed - last_temp_t) >= 30.0:
                    last_temp_t = now_elapsed
                    events.append(
                        ShieldEvent(
                            t_s=round(now_elapsed, 2),
                            kind="THERMAL_WARN",
                            message=f"GPU temperature {temp_c:.0f}C reached warning threshold {warn_temp_c:.0f}C",
                        )
                    )
            except Exception:
                pass
            stop_event.wait(max(0.2, poll_interval_s))

    monitor_thread = threading.Thread(target=_shield_loop, daemon=True)
    monitor_thread.start()
    try:
        exit_code = proc.wait()
    finally:
        stop_event.set()
        monitor_thread.join(timeout=1.5)
        if paused_wallpaper and wallpaper_exe:
            try:
                control_wallpaper_engine("play", exe=wallpaper_exe, dry_run=False)
            except Exception:
                pass

    duration_s = round(time.perf_counter() - t0, 2)

    oom_report = None
    if os.path.isfile(report_path):
        try:
            with open(report_path, encoding="utf-8") as fh:
                oom_report = json.load(fh)
        except Exception:
            pass
        try:
            os.remove(report_path)
        except OSError:
            pass

    dump_path: Optional[str] = None
    is_crash = exit_code != 0 or bool(oom_report and oom_report.get("oom_detected"))
    if is_crash:
        base_dir = Path(dump_dir).resolve() if dump_dir else Path.cwd()
        base_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        dump_file = base_dir / f"gpudoc_shield_crash_{stamp}.json"
        payload = {
            "command": resolved_cmd,
            "exit_code": exit_code,
            "duration_s": duration_s,
            "peak_vram_mb": round(float(stats["peak_vram"]), 1),
            "max_temp_c": stats["max_temp"],
            "max_shared_spill_mb": round(float(stats["max_shared"]), 1),
            "interventions": stats["interventions"],
            "events": [asdict(e) for e in events],
            "oom_report": oom_report,
        }
        dump_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        dump_path = str(dump_file)

    webhook_status: Optional[str] = None
    if webhook_url:
        status_word = "CRASHED" if is_crash else "COMPLETED"
        title = f"gpudoc shield: {status_word} (exit={exit_code})"
        msg_lines = [
            f"Command: {' '.join(resolved_cmd)}",
            f"Duration: {duration_s:.1f}s | Peak VRAM: {stats['peak_vram']:.0f} MiB | Interventions: {stats['interventions']}",
        ]
        if oom_report and oom_report.get("root_cause"):
            msg_lines.append(f"OOM Cause: {oom_report['root_cause']}")
        if dump_path:
            msg_lines.append(f"Crash Dump: {dump_path}")
        ok, st = send_webhook_notification(
            webhook_url,
            title=title,
            message="\n".join(msg_lines),
            event_type="crash" if is_crash else "completed",
        )
        webhook_status = st if ok else f"failed ({st})"

    return ShieldReport(
        command=resolved_cmd,
        exit_code=exit_code,
        duration_s=duration_s,
        peak_vram_mb=round(float(stats["peak_vram"]), 1),
        max_temp_c=stats["max_temp"],
        max_shared_spill_mb=round(float(stats["max_shared"]), 1),
        interventions=stats["interventions"],
        events=events,
        dump_path=dump_path,
        webhook_status=webhook_status,
        oom_report=oom_report,
    )
