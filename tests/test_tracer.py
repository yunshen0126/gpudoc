"""Tests for `gpudoc trace` interactive HTML VRAM timeline microscope."""

import html
import sys
from pathlib import Path

from gpudoc.tracer import TracePoint, TraceReport, render_trace_html, run_trace


def test_render_trace_html_escapes_and_embeds_json():
    rep = TraceReport(
        command=["python", "train.py"],
        exit_code=1,
        duration_s=2.5,
        gpu_name="RTX </script> Mock",
        vram_total_mb=12288.0,
        peak_vram_mb=3200.0,
        max_shared_spill_mb=64.0,
        avg_gpu_util=55.0,
        points=[
            TracePoint(0.0, 500.0, 0.0, 10.0, 5.0, 40.0, 40.0, 500),
            TracePoint(1.0, 3200.0, 64.0, 88.0, 60.0, 62.0, 120.0, 1777),
        ],
        oom_report={
            "oom_detected": True,
            "root_cause": "REPEATED_GRAPH_LEAK",
            "exception": "CUDA out of memory",
            "culprits": [{"filename": "demo.py", "line": 24, "function": "train", "total_mb": 2000.0, "block_count": 50, "code": "loss_hist.append(loss)"}],
        },
    )
    out = render_trace_html(rep, lang="zh")
    assert "<!DOCTYPE html>" in out
    assert "gpudoc-trace-data" in out
    assert html.escape("RTX </script> Mock") in out
    assert "<canvas id=\"timeline\"" in out
    assert "https://cdn." not in out
    assert "loss_hist.append(loss)" in out


def test_run_trace_writes_offline_html(tmp_path: Path):
    script = tmp_path / "quick_ok.py"
    script.write_text("import time; time.sleep(0.2)\n", encoding="utf-8")
    out_html = tmp_path / "trace_out.html"

    rep = run_trace([sys.executable, str(script)], out_html=str(out_html), interval_s=0.1, lang="en")
    assert rep.exit_code == 0
    assert out_html.is_file()
    content = out_html.read_text(encoding="utf-8")
    assert "gpudoc-trace-data" in content
    assert len(rep.points) >= 1
