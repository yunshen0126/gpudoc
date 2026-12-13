"""Tests for zero-dependency stdio MCP server."""

import json
import subprocess
import sys

from vramdoc.mcp_server import get_mcp_client_config, handle_jsonrpc_message


def test_mcp_jsonrpc_initialize_list_and_call():
    init_resp = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_resp is not None
    assert init_resp["result"]["serverInfo"]["name"] == "vramdoc"

    assert handle_jsonrpc_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None

    list_resp = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    names = {tool["name"] for tool in list_resp["result"]["tools"]}
    assert {"vramdoc_scan", "vramdoc_watch", "vramdoc_can_i_run", "vramdoc_bench", "vramdoc_fit"} <= names

    call_resp = handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "vramdoc_can_i_run", "arguments": {"model": "qwen2.5-7b", "vram_gb": 12.0, "offline": True}},
        }
    )
    assert call_resp["result"]["isError"] is False
    payload = json.loads(call_resp["result"]["content"][0]["text"])
    assert payload["model"]["name"] == "Qwen2.5-7B"


def test_mcp_stdio_subprocess_roundtrip():
    cfg = get_mcp_client_config()
    assert "vramdoc" in cfg["mcpServers"]
    reqs = (
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize"}) + "\n"
        + json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}) + "\n"
    )
    proc = subprocess.run(
        [sys.executable, "-m", "vramdoc.cli", "mcp"],
        input=reqs,
        text=True,
        capture_output=True,
        timeout=10,
    )
    assert proc.returncode == 0
    lines = [json.loads(line) for line in proc.stdout.strip().splitlines() if line.strip()]
    assert len(lines) == 2
    assert lines[0]["id"] == 1
    assert len(lines[1]["result"]["tools"]) == 5
