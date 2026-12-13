"""Stress & concurrency tests for gpudoc server, AST directory fixer, trace HTML, and estimator."""

import ast
import concurrent.futures
import json
import threading
import time
import urllib.request
from pathlib import Path

from gpudoc.estimator import BUILTIN_MODELS, estimate_can_i_run
from gpudoc.fixer import fix_directory
from gpudoc.launcher import build_launch_plan
from gpudoc.server import create_server
from gpudoc.tracer import TracePoint, TraceReport, render_trace_html


def test_stress_server_concurrent_requests():
    httpd, stop_ev, thread = create_server(
        host="127.0.0.1",
        port=0,
        token="stress_tok",
        lang="zh",
        poll_interval_s=0.4,
    )
    srv_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    srv_thread.start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    headers = {"Authorization": "Bearer stress_tok"}

    def _hit(i: int) -> int:
        kind = i % 10
        if kind in (0, 1, 2):
            req = urllib.request.Request(f"{base}/api/health", headers=headers)
        elif kind in (3, 4, 5):
            req = urllib.request.Request(f"{base}/api/status", headers=headers)
        elif kind in (6, 7, 8):
            req = urllib.request.Request(f"{base}/api/can?model=qwen2.5-7b&vram_gb=12&offline=1", headers=headers)
        else:
            req = urllib.request.Request(
                f"{base}/api/clean",
                data=json.dumps({"dry_run": True}).encode("utf-8"),
                headers={**headers, "Content-Type": "application/json"},
                method="POST",
            )
        with urllib.request.urlopen(req, timeout=20) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
            assert isinstance(payload, dict)
            return resp.status

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=20) as pool:
            statuses = list(pool.map(_hit, range(80)))
        assert len(statuses) == 80
        assert all(code == 200 for code in statuses)
    finally:
        stop_ev.set()
        httpd.shutdown()
        httpd.server_close()
        srv_thread.join(timeout=2.0)
        thread.join(timeout=2.0)


def test_stress_fix_directory_50_files_and_idempotency(tmp_path: Path):
    leaky_src = (
        "import torch\n"
        "def step(loss, log):\n"
        "    log.append(loss)\n"
        "    return log\n"
    )
    nograd_src = (
        "import torch\n"
        "def evaluate(model, loader):\n"
        "    for x in loader:\n"
        "        out = model(x)\n"
        "    return out\n"
    )
    clean_src = "def ok(x):\n    return x + 1\n"

    valid_files: list[Path] = []
    for i in range(50):
        sub = tmp_path / f"pkg_{i % 5}" / f"sub_{i % 3}"
        sub.mkdir(parents=True, exist_ok=True)
        fp = sub / f"mod_{i}.py"
        if i in (5, 19, 41):
            fp.write_text("def broken(:\n    pass\n", encoding="utf-8")
        elif i % 3 == 0:
            fp.write_text(leaky_src, encoding="utf-8")
            valid_files.append(fp)
        elif i % 3 == 1:
            fp.write_text(nograd_src, encoding="utf-8")
            valid_files.append(fp)
        else:
            fp.write_text(clean_src, encoding="utf-8")
            valid_files.append(fp)

    dry = fix_directory(str(tmp_path), apply=False, lang="en")
    assert dry.scanned_files == 50
    assert len(dry.skipped_syntax_errors) == 3
    assert dry.total_fixes >= 30

    applied = fix_directory(str(tmp_path), apply=True, lang="en")
    assert applied.applied is True
    assert applied.files_with_issues >= 25
    assert sum(1 for r in applied.reports if r.applied) >= 25
    for fp in valid_files:
        ast.parse(fp.read_text(encoding="utf-8"))

    second_pass = fix_directory(str(tmp_path), apply=False, lang="en")
    assert second_pass.total_fixes == 0


def test_stress_trace_html_10k_points():
    pts = [
        TracePoint(
            t_s=round(i * 0.5, 2),
            vram_mb=round(800.0 + (i % 500) * 12.5, 1),
            shared_spill_mb=0.0,
            gpu_util=float(80 + (i % 20)),
            mem_util=float(50 + (i % 30)),
            temp_c=65.0,
            power_w=155.0,
            sm_clock_mhz=1770,
        )
        for i in range(10000)
    ]
    rep = TraceReport(
        command=["python", "long_train.py"],
        exit_code=0,
        duration_s=5000.0,
        gpu_name="RTX 3060 Stress",
        vram_total_mb=12288.0,
        peak_vram_mb=7050.0,
        max_shared_spill_mb=0.0,
        avg_gpu_util=89.5,
        points=pts,
        oom_report=None,
    )
    t0 = time.perf_counter()
    html_out = render_trace_html(rep, lang="zh")
    elapsed = time.perf_counter() - t0
    assert elapsed < 3.0
    assert "gpudoc-trace-data" in html_out
    assert "https://cdn." not in html_out
    assert html_out.count('"t_s"') == 10000


def test_stress_estimator_all_builtin_models_and_vram_tiers():
    tiers = [4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 48.0, 80.0]
    count = 0
    for model_key in BUILTIN_MODELS:
        for vram in tiers:
            cir = estimate_can_i_run(model_key, vram_gb=vram, allow_network=False)
            lp = build_launch_plan(model_key, vram_gb=vram, allow_network=False, lang="zh")
            assert len(cir.scenarios) >= 1
            assert cir.gpu_total_gb == vram
            assert lp.primary_plan is not None
            assert lp.primary_plan.command_str
            count += 1
    assert count == len(BUILTIN_MODELS) * len(tiers)
