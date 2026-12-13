"""Permanent red-team & edge-case tests so CLI errors, NLP shell, and directory fix never regress."""

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

from click.testing import CliRunner

from gpudoc.cli import main
from gpudoc.fixer import fix_directory
from gpudoc.server import create_server
from gpudoc.shell import parse_shell_input


def test_redteam_invalid_cli_inputs_never_hang_or_dump_tracebacks(tmp_path: Path):
    runner = CliRunner()

    cases = [
        ["watch", "--duration", "-1"],
        ["watch", "--interval", "0"],
        ["can", "nonexistent-model-xyz", "--offline"],
        ["launch", "nonexistent-model-xyz", "--offline"],
        ["fit", "--target", "nope_missing_file_xyz.py:fn"],
        ["scan", "--device", "99"],
    ]
    for argv in cases:
        res = runner.invoke(main, argv)
        assert res.exit_code != 0, f"{argv} unexpectedly succeeded"
        assert "Traceback (most recent call last)" not in res.output, f"Raw traceback leaked for {argv}:\n{res.output}"

    broken = tmp_path / "broken.py"
    broken.write_text("def broken(:\n    pass\n", encoding="utf-8")
    fx_res = runner.invoke(main, ["fix", str(broken)])
    assert fx_res.exit_code != 0
    assert "Traceback (most recent call last)" not in fx_res.output


def test_shell_chinese_natural_language_routing_complete():
    assert parse_shell_input("帮我修一下 train.py") == ("fix", ["train.py"])
    assert parse_shell_input("自动修复 examples/leaky_oom_demo.py") == ("fix", ["examples/leaky_oom_demo.py"])
    assert parse_shell_input("追踪 train.py 显存") == ("trace", ["train.py"])
    assert parse_shell_input("护航 train.py") == ("shield", ["train.py"])
    assert parse_shell_input("启动 deepseek-r1-14b") == ("launch", ["deepseek-r1-14b"])
    assert parse_shell_input("怎么启动 qwen2.5-7b") == ("launch", ["qwen2.5-7b"])
    assert parse_shell_input("打开网页监控") == ("serve", [])
    assert parse_shell_input("web面板") == ("serve", [])
    assert parse_shell_input("跑一下 train.py") == ("run", ["train.py"])
    assert parse_shell_input("显存够不够跑 llama3.1-8b") == ("can", ["llama3.1-8b"])


def test_fix_directory_audits_project_and_skips_syntax_errors(tmp_path: Path):
    sub = tmp_path / "models"
    sub.mkdir()
    (sub / "train.py").write_text(
        "import torch\nlosses = []\nloss = torch.tensor(1.0)\nlosses.append(loss)\n",
        encoding="utf-8",
    )
    (sub / "broken.py").write_text("def oops(:\n    pass\n", encoding="utf-8")

    rep = fix_directory(str(tmp_path), apply=False, lang="zh")
    assert rep.scanned_files == 2
    assert rep.files_with_issues == 1
    assert rep.total_fixes == 1
    assert len(rep.skipped_syntax_errors) == 1

    runner = CliRunner()
    cli_res = runner.invoke(main, ["fix", str(tmp_path), "--json"])
    assert cli_res.exit_code == 0
    payload = json.loads(cli_res.output)
    assert payload["total_fixes"] == 1


def test_server_api_can_endpoint_and_auth():
    httpd, stop_ev, thread = create_server(host="127.0.0.1", port=0, token="tok999", lang="zh", poll_interval_s=0.5)
    srv_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    srv_thread.start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        try:
            urllib.request.urlopen(f"{base}/api/can?model=qwen2.5-7b&offline=1")
            raise AssertionError("Expected 401")
        except urllib.error.HTTPError as err:
            assert err.code == 401

        req = urllib.request.Request(
            f"{base}/api/can?model=qwen2.5-7b&offline=1&vram_gb=12",
            headers={"Authorization": "Bearer tok999"},
        )
        with urllib.request.urlopen(req) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert data["model"]["name"] == "Qwen2.5-7B"
            assert len(data["scenarios"]) >= 3
            assert data["primary_plan"]["engine"] in ("ollama", "llama-server", "vllm")

        try:
            bad_req = urllib.request.Request(
                f"{base}/api/can?model=qwen2.5-7b&offline=1&vram_gb=abc",
                headers={"Authorization": "Bearer tok999"},
            )
            urllib.request.urlopen(bad_req)
            raise AssertionError("Expected 400")
        except urllib.error.HTTPError as err:
            assert err.code == 400
    finally:
        stop_ev.set()
        httpd.shutdown()
        httpd.server_close()
        srv_thread.join(timeout=1.5)
        thread.join(timeout=1.5)
