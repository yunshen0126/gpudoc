"""End-to-end test for zero-invasion `vramdoc run` OOM Post-Mortem Coroner."""

import sys
from pathlib import Path

import pytest
import torch

from vramdoc.runner import run_monitored


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_run_monitored_catches_leaky_oom_line():
    demo = Path(__file__).resolve().parent.parent / "examples" / "leaky_oom_demo.py"
    rep = run_monitored([sys.executable, str(demo)], device_index=0, boost=False)
    assert rep.exit_code != 0
    assert rep.oom_report is not None
    assert rep.oom_report.get("oom_detected") is True
    culprits = rep.oom_report.get("culprits") or []
    assert len(culprits) >= 1
    top = culprits[0]
    assert "leaky_oom_demo.py" in top["filename"]
    assert top["line"] > 0
