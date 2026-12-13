"""Tests for `gpudoc launch` optimal LLM launcher planner."""

from gpudoc.launcher import build_launch_plan


def test_launch_plan_full_fit_qwen7b_on_12gb():
    rep = build_launch_plan("qwen2.5-7b", vram_gb=12.0, allow_network=False)
    assert rep.model_name == "Qwen2.5-7B"
    assert rep.selected_engine == "ollama"
    assert rep.primary_plan is not None
    assert rep.primary_plan.offload_pct == 100.0
    assert "ollama" in rep.primary_plan.command
    assert rep.primary_plan.env_vars["OLLAMA_FLASH_ATTENTION"] == "1"
    assert {p.engine for p in rep.plans} == {"ollama", "llama-server", "vllm"}


def test_launch_plan_partial_offload_when_tight():
    # DeepSeek-R1-14B (~8.6 GB Q4 weights) on 8 GB VRAM -> forces partial offload to llama-server
    rep = build_launch_plan("deepseek-r1-14b", vram_gb=8.0, allow_network=False)
    assert rep.selected_engine == "llama-server"
    assert rep.primary_plan is not None
    assert rep.primary_plan.offload_pct < 100.0
    assert "-ngl" in rep.primary_plan.command
