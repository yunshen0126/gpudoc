"""Zero-invasion Python startup hook for `gpudoc run` OOM Post-Mortem Coroner.

Activated strictly when ``GPUDOC_HOOK_ACTIVE=1``.
"""

from __future__ import annotations

import atexit
import builtins
import json
import linecache
import os
import sys
from pathlib import Path

_MIB = 1024.0 * 1024.0
_HOOK_DIR = str(Path(__file__).resolve().parent)
_RECORDER_ENABLED = False
_CAPTURED_TRACE_DATA: dict | None = None


def _chain_other_sitecustomize() -> None:
    """Import any user/env sitecustomize shadowed by our hook dir."""
    remaining = [p for p in sys.path if os.path.abspath(p) != os.path.abspath(_HOOK_DIR)]
    orig_path = list(sys.path)
    try:
        sys.path[:] = remaining
        import importlib.util

        spec = importlib.util.find_spec("sitecustomize")
        if spec and spec.origin and os.path.abspath(spec.origin) != os.path.abspath(__file__):
            mod = importlib.util.module_from_spec(spec)
            if spec.loader:
                spec.loader.exec_module(mod)
    except Exception:
        pass
    finally:
        sys.path[:] = orig_path


def _is_framework_frame(filename: str) -> bool:
    norm = (filename or "").replace("\\", "/").lower()
    if not norm or norm.startswith("<"):
        return True
    skip_tokens = (
        "/site-packages/torch/",
        "/site-packages/gpudoc/",
        "/lib/importlib",
        "/runpy.py",
        "gpudoc/src/gpudoc",
        "gpudoc_lab/src/gpudoc",
    )
    return any(tok in norm for tok in skip_tokens)


def _pick_user_frame(frames: list[dict]) -> tuple[str, int, str]:
    for fr in frames:
        fn = fr.get("filename", "")
        if not _is_framework_frame(fn):
            return fn, int(fr.get("line", 0)), str(fr.get("name", ""))
    if frames:
        fr = frames[0]
        return str(fr.get("filename", "<unknown>")), int(fr.get("line", 0)), str(fr.get("name", ""))
    return "<unknown>", 0, "<unknown>"


def _clean_oom_exception(exc_msg: str) -> str:
    """Strip verbose PyTorch allocation-conf boilerplate so the core OOM reason stays clean."""
    cleaned = exc_msg.strip()
    for marker in (
        "If reserved but unallocated memory is large",
        "See documentation for Memory Management",
    ):
        idx = cleaned.find(marker)
        if idx != -1:
            cleaned = cleaned[:idx].strip()
    return cleaned[:320]


def _get_context_lines(filename: str, line: int) -> list[dict]:
    """Capture neighboring source lines [line-1 .. line+3] around an allocation site."""
    if line <= 0 or not filename or filename.startswith("<"):
        return []
    rows = []
    for ln in range(max(1, line - 1), line + 4):
        txt = linecache.getline(filename, ln)
        if txt:
            rows.append({"line": ln, "text": txt.rstrip(), "is_target": ln == line})
    return rows


def _analyze_snapshot_for_oom(snap: dict, exc_msg: str, top_n: int = 5) -> dict:
    buckets: dict[tuple[str, int, str], dict] = {}
    total_active_bytes = 0
    total_reserved_bytes = 0
    largest_single_bytes = 0

    for seg in snap.get("segments", []):
        total_reserved_bytes += int(seg.get("total_size", 0))
        for blk in seg.get("blocks", []):
            if blk.get("state") != "active_allocated":
                continue
            sz = int(blk.get("size", 0))
            total_active_bytes += sz
            if sz > largest_single_bytes:
                largest_single_bytes = sz
            frames = blk.get("frames") or seg.get("frames") or []
            key = _pick_user_frame(frames)
            entry = buckets.setdefault(key, {"count": 0, "bytes": 0, "max_bytes": 0})
            entry["count"] += 1
            entry["bytes"] += sz
            if sz > entry["max_bytes"]:
                entry["max_bytes"] = sz

    if not buckets:
        for dev_trace in snap.get("device_traces", []):
            for ev in dev_trace:
                if ev.get("action") == "alloc" and ev.get("frames"):
                    sz = int(ev.get("size", 0))
                    key = _pick_user_frame(ev["frames"])
                    entry = buckets.setdefault(key, {"count": 0, "bytes": 0, "max_bytes": 0})
                    entry["count"] += 1
                    entry["bytes"] += sz
                    total_active_bytes += sz
                    if sz > largest_single_bytes:
                        largest_single_bytes = sz
                    if sz > entry["max_bytes"]:
                        entry["max_bytes"] = sz

    culprits = []
    for (fn, ln, func), info in sorted(buckets.items(), key=lambda kv: -kv[1]["bytes"])[:top_n]:
        code_line = linecache.getline(fn, ln).strip() if ln > 0 and fn != "<unknown>" else ""
        culprits.append(
            {
                "filename": fn,
                "line": ln,
                "function": func,
                "code": code_line,
                "context_lines": _get_context_lines(fn, ln),
                "block_count": info["count"],
                "total_mb": round(info["bytes"] / _MIB, 2),
                "max_block_mb": round(info["max_bytes"] / _MIB, 2),
            }
        )

    root_cause = "GENERAL_OOM"
    if culprits:
        top = culprits[0]
        fn_low = f"{top['filename']} {top['function']}".lower()
        if any(tok in fn_low for tok in ("eval", "val", "valid", "test", "infer")) and top["block_count"] >= 4:
            root_cause = "MISSING_NO_GRAD"
        elif top["block_count"] >= 15 and top["total_mb"] >= 100.0:
            root_cause = "REPEATED_GRAPH_LEAK"
        elif total_active_bytes > 0 and (largest_single_bytes / total_active_bytes) >= 0.45:
            root_cause = "SINGLE_HUGE_ALLOC"

    return {
        "oom_detected": bool(exc_msg),
        "exception": _clean_oom_exception(exc_msg) if exc_msg else "",
        "root_cause": root_cause if exc_msg else "NORMAL_EXIT",
        "total_active_mb": round(total_active_bytes / _MIB, 1),
        "total_reserved_mb": round(total_reserved_bytes / _MIB, 1),
        "culprits": culprits,
    }


def _dump_trace_snapshot() -> None:
    trace_path = os.environ.get("GPUDOC_TRACE_PATH", "")
    if not trace_path:
        return
    if _CAPTURED_TRACE_DATA is not None:
        try:
            with open(trace_path, "w", encoding="utf-8") as fh:
                json.dump(_CAPTURED_TRACE_DATA, fh, indent=2, ensure_ascii=False)
        except Exception:
            pass
        return

    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return
    try:
        cuda_mod = getattr(torch_mod, "cuda", None)
        if cuda_mod is None or not cuda_mod.is_available():
            return
        mem_mod = getattr(cuda_mod, "memory", None)
        if mem_mod is None or not hasattr(mem_mod, "_snapshot"):
            return
        snap = mem_mod._snapshot()
        data = _analyze_snapshot_for_oom(snap, "", top_n=15)
        data["peak_allocated_mb"] = round(cuda_mod.max_memory_allocated() / _MIB, 1)
        data["peak_reserved_mb"] = round(cuda_mod.max_memory_reserved() / _MIB, 1)
        with open(trace_path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, ensure_ascii=False)
    except Exception:
        pass


def _install_excepthook() -> None:
    prev_hook = sys.excepthook

    def _gpudoc_excepthook(exc_type, exc_val, exc_tb):
        global _CAPTURED_TRACE_DATA
        msg = str(exc_val)
        is_oom = exc_type.__name__ == "OutOfMemoryError" or "out of memory" in msg.lower()
        if is_oom:
            report_path = os.environ.get("GPUDOC_REPORT_PATH", "")
            trace_path = os.environ.get("GPUDOC_TRACE_PATH", "")
            torch_mod = sys.modules.get("torch")
            if torch_mod is not None and (report_path or trace_path):
                try:
                    snap = torch_mod.cuda.memory._snapshot()
                    if trace_path:
                        trace_rep = _analyze_snapshot_for_oom(snap, msg, top_n=15)
                        try:
                            trace_rep["peak_allocated_mb"] = round(torch_mod.cuda.max_memory_allocated() / _MIB, 1)
                            trace_rep["peak_reserved_mb"] = round(torch_mod.cuda.max_memory_reserved() / _MIB, 1)
                        except Exception:
                            pass
                        _CAPTURED_TRACE_DATA = trace_rep
                    if report_path:
                        report = _analyze_snapshot_for_oom(snap, msg, top_n=5)
                        with open(report_path, "w", encoding="utf-8") as fh:
                            json.dump(report, fh, indent=2, ensure_ascii=False)
                except Exception as inner:
                    try:
                        with open(report_path, "w", encoding="utf-8") as fh:
                            json.dump(
                                {
                                    "oom_detected": True,
                                    "exception": msg[:400],
                                    "root_cause": "GENERAL_OOM",
                                    "culprits": [],
                                    "hook_error": str(inner),
                                },
                                fh,
                            )
                    except Exception:
                        pass
        prev_hook(exc_type, exc_val, exc_tb)

    sys.excepthook = _gpudoc_excepthook


def _enable_cuda_recorder() -> bool:
    global _RECORDER_ENABLED
    if _RECORDER_ENABLED:
        return True
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return False
    cuda_mod = getattr(torch_mod, "cuda", None)
    mem_mod = getattr(cuda_mod, "memory", None)
    if mem_mod is None or not hasattr(mem_mod, "_record_memory_history"):
        return False
    try:
        if not cuda_mod.is_available():
            _RECORDER_ENABLED = True
            return True
        try:
            mem_mod._record_memory_history(enabled="all", stacks="python", max_entries=50000)
        except Exception:
            mem_mod._record_memory_history(max_entries=50000)
        _RECORDER_ENABLED = True
        return True
    except Exception:
        return False


def _patch_import_hook() -> None:
    orig_import = builtins.__import__

    def _wrapped_import(name, globals=None, locals=None, fromlist=(), level=0):
        mod = orig_import(name, globals, locals, fromlist, level)
        if not _RECORDER_ENABLED and (name == "torch" or name.startswith("torch.")):
            if _enable_cuda_recorder():
                builtins.__import__ = orig_import
        return mod

    builtins.__import__ = _wrapped_import


if os.environ.get("GPUDOC_HOOK_ACTIVE") == "1":
    _chain_other_sitecustomize()
    _install_excepthook()
    if os.environ.get("GPUDOC_TRACE_PATH"):
        atexit.register(_dump_trace_snapshot)
    if not _enable_cuda_recorder():
        _patch_import_hook()
