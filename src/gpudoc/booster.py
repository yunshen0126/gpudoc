"""Graceful VRAM booster & cleaner (`gpudoc clean` / `gpudoc boost`).

Reclaims GPU memory safely without killing user documents or OS shells:
- Unloads idle Ollama models via local HTTP API (`keep_alive: 0`).
- Pauses Wallpaper Engine via official `-control pause`, and automatically
  resumes playback (`-control play`) when `boost_context` exits.
- Terminates suspected zombie/hung compute processes only with explicit `--yes`.
"""

from __future__ import annotations

import json
import socket
import subprocess
import time
import urllib.parse
import urllib.request
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from typing import Iterator, Optional

import psutil

from gpudoc.scanner import scan_gpu


@dataclass
class CleanAction:
    """Single reclamation action performed or planned."""

    action: str  # ollama_unload | wallpaper_pause | wallpaper_play | kill_zombie
    target: str
    status: str  # applied | dry_run | skipped | failed
    detail: str
    reclaimed_est_mb: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class CleanReport:
    """Summary of VRAM reclamation actions and measured free VRAM delta."""

    dry_run: bool
    before_free_mb: float
    after_free_mb: float
    net_freed_mb: float
    actions: list[CleanAction] = field(default_factory=list)
    wallpaper_exe_paused: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "dry_run": self.dry_run,
            "before_free_mb": round(self.before_free_mb, 1),
            "after_free_mb": round(self.after_free_mb, 1),
            "net_freed_mb": round(self.net_freed_mb, 1),
            "actions": [a.to_dict() for a in self.actions],
            "wallpaper_exe_paused": self.wallpaper_exe_paused,
        }


def unload_ollama_models(
    dry_run: bool = False,
    base_url: str = "http://127.0.0.1:11434",
    timeout: float = 1.0,
) -> list[CleanAction]:
    """Query local Ollama `/api/ps` and gracefully unload any loaded VRAM models."""
    actions: list[CleanAction] = []
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        with socket.create_connection((host, port), timeout=min(0.08, timeout)):
            pass
    except OSError:
        return []

    ps_url = f"{base_url.rstrip('/')}/api/ps"
    try:
        with urllib.request.urlopen(ps_url, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return []

    models = data.get("models") or []
    for m in models:
        name = m.get("name") or m.get("model") or ""
        if not name:
            continue
        vram_mb = round(float(m.get("size_vram", 0)) / (1024.0 * 1024.0), 1)
        if dry_run:
            actions.append(
                CleanAction(
                    action="ollama_unload",
                    target=name,
                    status="dry_run",
                    detail=f"Would unload Ollama model '{name}' (~{vram_mb:.0f} MiB)",
                    reclaimed_est_mb=vram_mb,
                )
            )
            continue

        gen_url = f"{base_url.rstrip('/')}/api/generate"
        payload = json.dumps({"model": name, "keep_alive": 0}).encode("utf-8")
        req = urllib.request.Request(
            gen_url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=3.0):
                pass
            actions.append(
                CleanAction(
                    action="ollama_unload",
                    target=name,
                    status="applied",
                    detail=f"Unloaded Ollama model '{name}' (~{vram_mb:.0f} MiB)",
                    reclaimed_est_mb=vram_mb,
                )
            )
        except Exception as exc:
            actions.append(
                CleanAction(
                    action="ollama_unload",
                    target=name,
                    status="failed",
                    detail=f"Failed to unload '{name}': {exc}",
                    reclaimed_est_mb=0.0,
                )
            )
    return actions


def find_wallpaper_engine_exe() -> Optional[str]:
    """Return executable path if Wallpaper Engine is currently running."""
    for proc in psutil.process_iter(["name", "exe"]):
        try:
            name = (proc.info.get("name") or "").lower()
            if name in ("wallpaper64.exe", "wallpaper32.exe"):
                exe = proc.info.get("exe") or ""
                if exe:
                    return exe
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
    return None


def control_wallpaper_engine(
    action: str,
    exe: Optional[str] = None,
    dry_run: bool = False,
) -> Optional[CleanAction]:
    """Pause or resume Wallpaper Engine cleanly via its `-control` CLI."""
    if action not in ("pause", "play"):
        raise ValueError("action must be 'pause' or 'play'")
    exe_path = exe or find_wallpaper_engine_exe()
    if not exe_path:
        return None

    act_code = "wallpaper_pause" if action == "pause" else "wallpaper_play"
    if dry_run:
        return CleanAction(
            action=act_code,
            target="Wallpaper Engine",
            status="dry_run",
            detail=f"Would run `{exe_path} -control {action}`",
            reclaimed_est_mb=90.0 if action == "pause" else 0.0,
        )

    try:
        subprocess.run(
            [exe_path, "-control", action],
            capture_output=True,
            timeout=3.0,
            check=False,
        )
        return CleanAction(
            action=act_code,
            target="Wallpaper Engine",
            status="applied",
            detail=f"Wallpaper Engine {action}d gracefully",
            reclaimed_est_mb=90.0 if action == "pause" else 0.0,
        )
    except Exception as exc:
        return CleanAction(
            action=act_code,
            target="Wallpaper Engine",
            status="failed",
            detail=f"Wallpaper control error: {exc}",
        )


def cleanup_zombie_processes(
    device_index: int = 0,
    dry_run: bool = False,
    yes: bool = False,
) -> list[CleanAction]:
    """Inspect or terminate suspected zombie GPU compute processes."""
    rep = scan_gpu(device_index=device_index)
    actions: list[CleanAction] = []
    for p in rep.processes:
        if not p.suspected_zombie:
            continue
        target = f"{p.name} (PID {p.pid})"
        if dry_run or not yes:
            actions.append(
                CleanAction(
                    action="kill_zombie",
                    target=target,
                    status="dry_run" if dry_run else "skipped",
                    detail=f"Suspected zombie holding {p.dedicated_mb:.0f} MiB (pass --yes to terminate)",
                    reclaimed_est_mb=p.dedicated_mb,
                )
            )
            continue
        try:
            psutil.Process(p.pid).terminate()
            actions.append(
                CleanAction(
                    action="kill_zombie",
                    target=target,
                    status="applied",
                    detail=f"Terminated zombie PID {p.pid} (~{p.dedicated_mb:.0f} MiB)",
                    reclaimed_est_mb=p.dedicated_mb,
                )
            )
        except Exception as exc:
            actions.append(
                CleanAction(
                    action="kill_zombie",
                    target=target,
                    status="failed",
                    detail=f"Unable to terminate PID {p.pid}: {exc}",
                )
            )
    return actions


def clean_vram(
    device_index: int = 0,
    dry_run: bool = False,
    include_ollama: bool = True,
    include_wallpaper: bool = True,
    include_zombies: bool = False,
    yes: bool = False,
) -> CleanReport:
    """Run safe background VRAM cleanup and measure real reclaimed MiB."""
    before = scan_gpu(device_index=device_index).device.free_mb
    actions: list[CleanAction] = []
    paused_exe: Optional[str] = None

    if include_ollama:
        actions.extend(unload_ollama_models(dry_run=dry_run))

    if include_wallpaper:
        exe = find_wallpaper_engine_exe()
        if exe:
            act = control_wallpaper_engine("pause", exe=exe, dry_run=dry_run)
            if act:
                actions.append(act)
                if act.status == "applied":
                    paused_exe = exe

    if include_zombies:
        actions.extend(cleanup_zombie_processes(device_index=device_index, dry_run=dry_run, yes=yes))

    if not dry_run and any(a.status == "applied" for a in actions):
        time.sleep(0.8)

    after = before if dry_run else scan_gpu(device_index=device_index).device.free_mb
    return CleanReport(
        dry_run=dry_run,
        before_free_mb=before,
        after_free_mb=after,
        net_freed_mb=round(after - before, 1),
        actions=actions,
        wallpaper_exe_paused=paused_exe,
    )


@contextmanager
def boost_context(
    device_index: int = 0,
    enabled: bool = True,
    include_ollama: bool = True,
    include_wallpaper: bool = True,
) -> Iterator[Optional[CleanReport]]:
    """Pause wallpaper / unload Ollama before a job, and restore wallpaper on exit."""
    if not enabled:
        yield None
        return

    report = clean_vram(
        device_index=device_index,
        dry_run=False,
        include_ollama=include_ollama,
        include_wallpaper=include_wallpaper,
        include_zombies=False,
    )
    try:
        yield report
    finally:
        if report.wallpaper_exe_paused:
            control_wallpaper_engine("play", exe=report.wallpaper_exe_paused, dry_run=False)
