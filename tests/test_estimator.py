"""Tests for gpudoc.estimator (zero-download can-i-run)."""

import json

from gpudoc.estimator import estimate_can_i_run, resolve_model_spec, spec_from_hf_config


def test_builtin_qwen7b_on_12gb_vs_24gb():
    r12 = estimate_can_i_run("qwen2.5-7b", vram_gb=12.0, seq_len=2048, allow_network=False)
    by_mode12 = {s.mode: s for s in r12.scenarios}
    assert not by_mode12["infer_fp16"].fits
    assert by_mode12["infer_q4"].fits
    assert by_mode12["train_qlora"].fits
    assert not by_mode12["train_full"].fits
    assert r12.max_q4_context is not None and r12.max_q4_context >= 16384

    r24 = estimate_can_i_run("qwen2.5-7b", vram_gb=24.0, seq_len=2048, allow_network=False)
    by_mode24 = {s.mode: s for s in r24.scenarios}
    assert by_mode24["infer_fp16"].fits


def test_local_config_json_resolution(tmp_path):
    cfg = {
        "hidden_size": 2048,
        "num_hidden_layers": 24,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "intermediate_size": 5632,
        "vocab_size": 32000,
        "max_position_embeddings": 16384,
    }
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(json.dumps(cfg), encoding="utf-8")
    spec = resolve_model_spec(str(tmp_path), allow_network=False)
    assert spec.source == "local_config.json"
    assert 0.8 <= spec.params_b <= 2.0
    assert spec.num_kv_heads == 4

    s2 = spec_from_hf_config("test", cfg)
    assert s2.params_b == spec.params_b


def test_2026_models_and_multimodal_text_config(tmp_path):
    for key, expected in [
        ("qwen3-8b", "Qwen3-8B"),
        ("qwen3-30b-a3b", "Qwen3-30B-A3B"),
        ("gemma3-12b", "Gemma-3-12B"),
        ("deepseek-v3", "DeepSeek-V3"),
        ("wan2.1-14b", "Wan2.1"),
    ]:
        rep = estimate_can_i_run(key, vram_gb=24.0, allow_network=False)
        assert expected in rep.model.name

    mm_cfg = {
        "architectures": ["Gemma3ForConditionalGeneration"],
        "text_config": {
            "hidden_size": 3840,
            "num_hidden_layers": 48,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "intermediate_size": 15360,
            "vocab_size": 262208,
            "max_position_embeddings": 131072,
        },
    }
    p = tmp_path / "config.json"
    p.write_text(json.dumps(mm_cfg), encoding="utf-8")
    spec = resolve_model_spec(str(p), allow_network=False)
    assert spec.num_layers == 48
    assert spec.num_kv_heads == 8
    assert 8.0 <= spec.params_b <= 16.0
