"""End-to-end tests for zero-invasion `gpudoc run` OOM Post-Mortem Coroner."""

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from gpudoc.runner import run_monitored  # noqa: E402


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_run_monitored_catches_leaky_oom_line():
    demo = Path(__file__).resolve().parent.parent / "examples" / "leaky_oom_demo.py"
    rep = run_monitored([sys.executable, str(demo)], device_index=0, boost=False)
    assert rep.exit_code != 0
    assert rep.oom_report is not None
    assert rep.oom_report.get("oom_detected") is True
    assert rep.oom_report.get("root_cause") == "REPEATED_GRAPH_LEAK"
    culprits = rep.oom_report.get("culprits") or []
    assert len(culprits) >= 1
    assert "leaky_oom_demo.py" in culprits[0]["filename"]
    assert culprits[0]["line"] > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_run_monitored_catches_missing_nograd_in_eval():
    demo = Path(__file__).resolve().parent.parent / "examples" / "missing_nograd_oom_demo.py"
    rep = run_monitored([sys.executable, str(demo)], device_index=0, boost=False)
    assert rep.exit_code != 0
    assert rep.oom_report is not None
    assert rep.oom_report.get("oom_detected") is True
    assert rep.oom_report.get("root_cause") == "MISSING_NO_GRAD"
    culprits = rep.oom_report.get("culprits") or []
    assert len(culprits) >= 1
    assert "missing_nograd_oom_demo.py" in culprits[0]["filename"]
