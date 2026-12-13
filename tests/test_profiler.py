"""Tests for gpudoc.profiler."""

import pytest

torch = pytest.importorskip("torch")
from gpudoc.presets import get_preset  # noqa: E402
from gpudoc.profiler import diagnose, find_max_batch  # noqa: E402


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_find_max_batch_respects_tight_budget():
    spec = get_preset("mlp_heavy")
    # Tiny tight budget should clamp max batch cleanly without crashing
    max_bs, outcome, _ = find_max_batch(
        spec,
        dtype=None,
        use_grad_checkpoint=False,
        device_index=0,
        budget_mb=350.0,
        max_batch_size=32,
    )
    assert 1 <= max_bs <= 32
    assert outcome is not None
    assert outcome.peak_reserved_mb <= 350.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_diagnose_mlp_heavy_end_to_end():
    spec = get_preset("mlp_heavy")
    report = diagnose(
        spec,
        device_index=0,
        target_effective_batch=32,
        max_batch_size=16,
        headroom_mb=512.0,
        include_recipes=["fp32", "amp_fp16"],
    )
    assert report.param_count > 0
    assert report.anatomy is not None
    assert report.anatomy.params_mb > 0
    assert len(report.anatomy.hotspots) > 0
    assert len(report.recipes) == 2
    assert all(r.max_safe_batch > 0 for r in report.recipes)
    # Small model using < 65% of budget should not spam Gradient Checkpointing advice
    assert not any(p.code == "CKPT" for p in report.prescriptions)
