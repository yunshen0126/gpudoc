"""Tests for Agent-style interactive shell parser, .py auto-resolve, and OOM message cleanup."""

import sys

from gpudoc.runner import normalize_command
from gpudoc.shell import parse_shell_input


def test_parse_shell_slash_and_natural_queries():
    assert parse_shell_input("/scan") == ("scan", [])
    assert parse_shell_input("/s --all") == ("scan", ["--all"])
    assert parse_shell_input("谁占了显存") == ("scan", [])
    assert parse_shell_input("多卡谁占了") == ("scan", ["--all"])
    assert parse_shell_input("能跑 qwen2.5-7b 吗") == ("can", ["qwen2.5-7b"])
    assert parse_shell_input("/can deepseek-r1-14b") == ("can", ["deepseek-r1-14b"])
    assert parse_shell_input("清场") == ("clean", [])
    assert parse_shell_input("/fit resnet50") == ("fit", ["resnet50"])
    assert parse_shell_input("/fix train.py --apply") == ("fix", ["train.py", "--apply"])
    assert parse_shell_input("/trace train.py") == ("trace", ["train.py"])
    assert parse_shell_input("/shield train.py") == ("shield", ["train.py"])
    assert parse_shell_input("/launch qwen2.5-7b") == ("launch", ["qwen2.5-7b"])
    assert parse_shell_input("/serve") == ("serve", [])
    assert parse_shell_input("train.py --epochs 10") == ("run", ["train.py", "--epochs", "10"])
    assert parse_shell_input("qwen2.5-7b") == ("can", ["qwen2.5-7b"])
    assert parse_shell_input("/q") == ("exit", [])


def test_normalize_command_prepends_python_for_py_scripts():
    assert normalize_command(["train.py", "--lr", "1e-4"]) == [sys.executable, "train.py", "--lr", "1e-4"]
    assert normalize_command(["python", "train.py"]) == ["python", "train.py"]
