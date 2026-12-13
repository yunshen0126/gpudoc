"""Zero-dependency stdio MCP Server (`gpudoc mcp`) for AI Coding Agents.

Implements JSON-RPC 2.0 over stdio (MCP protocol 2024-11-05) so Cursor,
Claude Code, Antigravity, and other agents can inspect live GPU/VRAM state.
"""

from __future__ import annotations

import json
import sys
from typing import Any, Optional

from gpudoc import __version__

PROTOCOL_VERSION = "2024-11-05"

TOOLS_SPEC: list[dict[str, Any]] = [
    {
        "name": "gpudoc_scan",
        "description": "Inspect real per-process GPU VRAM usage (works on Windows WDDM and Linux multi-GPU servers), detect VRAM assassins and zombie holders, and recommend the cleanest GPU.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "device": {"type": "integer", "default": 0, "description": "CUDA GPU index."},
                "all_gpus": {"type": "boolean", "default": False, "description": "Scan all visible GPUs."},
            },
        },
    },
    {
        "name": "gpudoc_watch",
        "description": "Sample live GPU/CPU telemetry to diagnose thermal throttling, power caps, GPU starvation (DataLoader bottleneck), VRAM leaks, or noisy neighbors.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "device": {"type": "integer", "default": 0},
                "duration": {"type": "number", "default": 3.0, "description": "Sampling window in seconds (1-30)."},
                "pid": {"type": ["integer", "null"], "default": None, "description": "Optional target process PID."},
            },
        },
    },
    {
        "name": "gpudoc_can_i_run",
        "description": "Zero-download VRAM feasibility check for LLMs/Diffusion/Audio models across FP16, INT8, Q4, LoRA, QLoRA, and Full Fine-Tune, plus max safe Q4 context length.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "model": {"type": "string", "description": "Model name or HuggingFace ID (e.g. qwen2.5-7b, Qwen/Qwen2.5-7B-Instruct)."},
                "seq_len": {"type": "integer", "default": 2048},
                "batch_size": {"type": "integer", "default": 1},
                "vram_gb": {"type": ["number", "null"], "default": None, "description": "Optional override GPU VRAM in GB."},
                "offline": {"type": "boolean", "default": False},
            },
            "required": ["model"],
        },
    },
    {
        "name": "gpudoc_bench",
        "description": "Measure empirical GEMM TFLOPS (FP32/TF32/FP16/BF16), VRAM copy bandwidth, PCIe H2D pageable vs pinned speed, and Roofline Ridge Points.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "device": {"type": "integer", "default": 0},
                "quick": {"type": "boolean", "default": True},
            },
        },
    },
    {
        "name": "gpudoc_fit",
        "description": "Profile PyTorch VRAM anatomy, find WDDM spill-safe max batch sizes across FP32/AMP/GradCkpt, and return actionable prescriptions.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "preset": {"type": ["string", "null"], "default": None, "description": "Preset name: resnet50, vit_b_16, gpt2_small, mlp_heavy."},
                "target": {"type": ["string", "null"], "default": None, "description": "Custom target formatted as path/to/file.py:func_name."},
                "max_batch": {"type": "integer", "default": 64},
                "target_batch": {"type": "integer", "default": 32},
                "device": {"type": "integer", "default": 0},
            },
        },
    },
    {
        "name": "gpudoc_fix_preview",
        "description": "Safely analyze a PyTorch Python script via AST without modifying files, returning detected OOM/performance bugs and unified diff.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "script_path": {"type": "string", "description": "Path to target Python script."},
                "apply": {"type": "boolean", "default": False, "description": "Set true to apply patch in-place with .bak backup."},
            },
            "required": ["script_path"],
        },
    },
    {
        "name": "gpudoc_launch_plan",
        "description": "Compute optimal quantization, context window, and GPU layer offload commands for Ollama, llama-server, and vLLM.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "model": {"type": "string", "description": "Model name or HuggingFace repo ID."},
                "engine": {"type": "string", "default": "auto", "description": "auto, ollama, llama-server, or vllm."},
                "vram_gb": {"type": ["number", "null"], "default": None},
                "offline": {"type": "boolean", "default": False},
            },
            "required": ["model"],
        },
    },
]


def _execute_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    if name == "gpudoc_scan":
        from gpudoc.scanner import scan_all_gpus, scan_gpu

        if args.get("all_gpus"):
            return {"gpus": [r.to_dict() for r in scan_all_gpus()]}
        return scan_gpu(device_index=int(args.get("device", 0))).to_dict()

    if name == "gpudoc_watch":
        from gpudoc.watcher import watch_gpu

        dur = min(max(float(args.get("duration", 3.0)), 0.5), 30.0)
        pid_val = args.get("pid")
        rep = watch_gpu(
            device_index=int(args.get("device", 0)),
            duration=dur,
            interval=0.5,
            pid=int(pid_val) if pid_val is not None else None,
        )
        return rep.to_dict(include_samples=False)

    if name == "gpudoc_can_i_run":
        from gpudoc.estimator import estimate_can_i_run

        vram_val = args.get("vram_gb")
        rep = estimate_can_i_run(
            model_query=str(args["model"]),
            vram_gb=float(vram_val) if vram_val is not None else None,
            seq_len=int(args.get("seq_len", 2048)),
            batch_size=int(args.get("batch_size", 1)),
            allow_network=not bool(args.get("offline", False)),
        )
        return rep.to_dict()

    if name == "gpudoc_bench":
        from gpudoc.benchmark import run_benchmark

        rep = run_benchmark(
            device_index=int(args.get("device", 0)),
            quick=bool(args.get("quick", True)),
            save_cache=True,
        )
        return rep.to_dict()

    if name == "gpudoc_fit":
        from gpudoc.presets import get_preset, load_custom_target
        from gpudoc.profiler import diagnose

        preset = args.get("preset")
        target = args.get("target")
        if bool(preset) == bool(target):
            raise ValueError("Provide exactly one of 'preset' or 'target'.")
        spec = get_preset(str(preset)) if preset else load_custom_target(str(target))
        rep = diagnose(
            spec,
            device_index=int(args.get("device", 0)),
            target_effective_batch=int(args.get("target_batch", 32)),
            max_batch_size=int(args.get("max_batch", 64)),
        )
        return rep.to_dict()

    if name == "gpudoc_fix_preview":
        from dataclasses import asdict

        from gpudoc.fixer import fix_script

        rep = fix_script(
            script_path=str(args["script_path"]),
            apply=bool(args.get("apply", False)),
            verify=False,
        )
        return asdict(rep)

    if name == "gpudoc_launch_plan":
        from gpudoc.launcher import build_launch_plan

        vram_val = args.get("vram_gb")
        rep = build_launch_plan(
            model_query=str(args["model"]),
            engine=str(args.get("engine", "auto")),
            vram_gb=float(vram_val) if vram_val is not None else None,
            allow_network=not bool(args.get("offline", False)),
        )
        return rep.to_dict()

    raise ValueError(f"Unknown tool: {name}")


def handle_jsonrpc_message(msg: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Handle one MCP JSON-RPC 2.0 request and return response dict (or None for notifications)."""
    method = msg.get("method")
    msg_id = msg.get("id")
    params = msg.get("params") or {}

    if method == "notifications/initialized" or msg_id is None:
        return None

    try:
        if method == "initialize":
            result = {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "gpudoc", "version": __version__},
            }
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = {"tools": TOOLS_SPEC}
        elif method == "tools/call":
            tool_name = str(params.get("name", ""))
            tool_args = params.get("arguments") or {}
            try:
                payload = _execute_tool(tool_name, tool_args)
                result = {
                    "content": [
                        {"type": "text", "text": json.dumps(payload, indent=2, ensure_ascii=False)}
                    ],
                    "isError": False,
                }
            except Exception as exc:
                result = {
                    "content": [{"type": "text", "text": f"Tool error: {exc}"}],
                    "isError": True,
                }
        else:
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            }

        return {"jsonrpc": "2.0", "id": msg_id, "result": result}
    except Exception as exc:
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "error": {"code": -32603, "message": str(exc)},
        }


def get_mcp_client_config() -> dict[str, Any]:
    """Return ready-to-paste MCP client configuration for Cursor/Claude/Antigravity."""
    return {
        "mcpServers": {
            "gpudoc": {
                "command": sys.executable,
                "args": ["-m", "gpudoc.cli", "mcp"],
            }
        }
    }


def serve_stdio() -> None:
    """Run blocking stdio JSON-RPC 2.0 MCP server loop."""
    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer

    while True:
        line_bytes = stdin.readline()
        if not line_bytes:
            break
        line = line_bytes.decode("utf-8", errors="replace").strip()
        if not line:
            continue

        # Support optional LSP-style Content-Length framing as well as newline JSON
        if line.lower().startswith("content-length:"):
            length = int(line.split(":", 1)[1].strip())
            # consume empty header separator line
            while True:
                hdr = stdin.readline()
                if not hdr or hdr.strip() == b"":
                    break
            body_bytes = stdin.read(length)
            if not body_bytes:
                break
            raw_json = body_bytes.decode("utf-8", errors="replace")
            framed = True
        else:
            raw_json = line
            framed = False

        try:
            msg = json.loads(raw_json)
        except json.JSONDecodeError as exc:
            sys.stderr.write(f"[gpudoc mcp] invalid json: {exc}\n")
            sys.stderr.flush()
            continue

        resp = handle_jsonrpc_message(msg)
        if resp is not None:
            encoded = json.dumps(resp, ensure_ascii=False).encode("utf-8")
            if framed:
                stdout.write(f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii") + encoded)
            else:
                stdout.write(encoded + b"\n")
            stdout.flush()
