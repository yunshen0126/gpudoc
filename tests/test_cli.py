"""CLI smoke tests for gpudoc."""

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from gpudoc.cli import main


def test_cli_help_and_version():
    runner = CliRunner()
    res = runner.invoke(main, ["--help"])
    assert res.exit_code == 0
    assert "scan" in res.output
    assert "watch" in res.output
    assert "doctor" in res.output
    assert "Monitor & Inspect" in res.output
    assert "Run, Debug & Auto-Fix" in res.output
    assert "Models & Tuning" in res.output
    assert "AI Agents" in res.output
    assert "bench" in res.output
    assert "fit" in res.output
    assert "fix" in res.output
    assert "trace" in res.output
    assert "shield" in res.output
    assert "launch" in res.output
    assert "serve" in res.output
    assert "can-i-run" not in res.output

    ver = runner.invoke(main, ["--version"])
    assert ver.exit_code == 0
    assert "2.3.0" in ver.output


def test_cli_new_v03_commands():
    runner = CliRunner()
    cir = runner.invoke(main, ["can", "qwen2.5-7b", "--vram-gb", "12", "--offline", "--json"])
    assert cir.exit_code == 0
    assert json.loads(cir.output)["model"]["name"] == "Qwen2.5-7B"

    cln = runner.invoke(main, ["clean", "--dry-run", "--no-ollama", "--json"])
    assert cln.exit_code == 0
    assert json.loads(cln.output)["dry_run"] is True

    mcp_cfg = runner.invoke(main, ["mcp", "--print-config"])
    assert mcp_cfg.exit_code == 0
    assert "gpudoc" in json.loads(mcp_cfg.output)["mcpServers"]

    lnch = runner.invoke(main, ["launch", "qwen2.5-7b", "--vram-gb", "12", "--offline", "--json"])
    assert lnch.exit_code == 0
    assert json.loads(lnch.output)["selected_engine"] == "ollama"

    demo_path = str(Path(__file__).resolve().parent.parent / "examples" / "leaky_oom_demo.py")
    fx = runner.invoke(main, ["fix", demo_path, "--json"])
    assert fx.exit_code == 0
    assert len(json.loads(fx.output)["fixes"]) >= 1

    import os
    import sys
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        out_html = os.path.join(td, "cli_run_trace.html")
        tr = runner.invoke(main, ["run", "--trace", "--trace-out", out_html, sys.executable, "-c", "print('ok')"])
        assert tr.exit_code == 0
        assert os.path.isfile(out_html)


def test_cli_bare_and_bilingual_scan():
    runner = CliRunner()
    bare = runner.invoke(main, ["--lang", "zh"])
    assert bare.exit_code == 0
    assert "显存" in bare.output

    en = runner.invoke(main, ["scan", "--lang", "en"])
    assert en.exit_code == 0
    assert "VRAM" in en.output


def test_cli_doctor_json():
    runner = CliRunner()
    res = runner.invoke(main, ["doctor", "--json"])
    assert res.exit_code == 0
    data = json.loads(res.output)
    assert "scan" in data and "watch" in data


def test_cli_scan_and_watch_json():
    runner = CliRunner()
    s_res = runner.invoke(main, ["scan", "--json"])
    assert s_res.exit_code == 0
    s_data = json.loads(s_res.output)
    assert "device" in s_data and "processes" in s_data

    all_res = runner.invoke(main, ["scan", "--all", "--json"])
    assert all_res.exit_code == 0
    all_data = json.loads(all_res.output)
    assert isinstance(all_data, list) and len(all_data) >= 1

    w_res = runner.invoke(main, ["watch", "--duration", "0.8", "--interval", "0.3", "--json"])
    assert w_res.exit_code == 0
    w_data = json.loads(w_res.output)
    assert "findings" in w_data and w_data["sample_count"] >= 2


def test_cli_bench_and_fit_json():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA/ROCm GPU required")
    runner = CliRunner()
    b_res = runner.invoke(main, ["bench", "--quick", "--no-cache", "--json"])
    assert b_res.exit_code == 0
    b_data = json.loads(b_res.output)
    assert b_data["vram_bw_gbs"] > 0

    f_res = runner.invoke(main, ["fit", "--preset", "mlp_heavy", "--max-batch", "16", "--json"])
    assert f_res.exit_code == 0
    f_data = json.loads(f_res.output)
    assert f_data["anatomy"] is not None
    assert len(f_data["recipes"]) >= 2
