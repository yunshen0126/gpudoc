"""Tests for zero-dependency stdio MCP server."""

import json
import subprocess
import sys
from pathlib import Path

from gpudoc.mcp_server import get_mcp_client_config, handle_jsonrpc_message


def test_mcp_jsonrpc_initialize_list_and_call():
    init_resp = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_resp is not None
    assert init_resp["result"]["serverInfo"]["name"] == "gpudoc"

    assert handle_jsonrpc_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None

    list_resp = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    names = {tool["name"] for tool in list_resp["result"]["tools"]}
    assert {
        "gpudoc_scan",
        "gpudoc_watch",
        "gpudoc_can_i_run",
        "gpudoc_bench",
        "gpudoc_fit",
        "gpudoc_fix_preview",
        "gpudoc_launch_plan",
    } <= names

    call_resp = handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "gpudoc_can_i_run", "arguments": {"model": "qwen2.5-7b", "vram_gb": 12.0, "offline": True}},
        }
    )
    assert call_resp["result"]["isError"] is False
    payload = json.loads(call_resp["result"]["content"][0]["text"])
    assert payload["model"]["name"] == "Qwen2.5-7B"


def test_mcp_stdio_subprocess_roundtrip():
    cfg = get_mcp_client_config()
    assert "gpudoc" in cfg["mcpServers"]
    reqs = (
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize"}) + "\n"
        + json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}) + "\n"
    )
    proc = subprocess.run(
        [sys.executable, "-m", "gpudoc.cli", "mcp"],
        input=reqs,
        text=True,
        capture_output=True,
        timeout=10,
    )
    assert proc.returncode == 0
    lines = [json.loads(line) for line in proc.stdout.strip().splitlines() if line.strip()]
    assert len(lines) == 2
    assert lines[0]["id"] == 1
    assert len(lines[1]["result"]["tools"]) == 7

    demo_path = str(Path(__file__).resolve().parent.parent / "examples" / "leaky_oom_demo.py")
    fix_resp = handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "gpudoc_fix_preview", "arguments": {"script_path": demo_path}},
        }
    )
    assert fix_resp["result"]["isError"] is False
    fix_payload = json.loads(fix_resp["result"]["content"][0]["text"])
    assert len(fix_payload["fixes"]) >= 1

    launch_resp = handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {"name": "gpudoc_launch_plan", "arguments": {"model": "qwen2.5-7b", "vram_gb": 12.0, "offline": True}},
        }
    )
    assert launch_resp["result"]["isError"] is False
    assert json.loads(launch_resp["result"]["content"][0]["text"])["selected_engine"] == "ollama"
