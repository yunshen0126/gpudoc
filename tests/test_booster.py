"""Tests for vramdoc.booster (graceful cleaner & boost context)."""

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
import threading

from vramdoc.booster import boost_context, clean_vram, unload_ollama_models


def test_unload_ollama_models_against_mock_server():
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/api/ps":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps({"models": [{"name": "qwen2.5:7b", "size_vram": 4096 * 1024 * 1024}]}).encode())

        def do_POST(self):
            ln = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(ln).decode())
            calls.append((self.path, body))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *args):
            pass

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        dry = unload_ollama_models(dry_run=True, base_url=base)
        assert len(dry) == 1 and dry[0].status == "dry_run" and calls == []

        applied = unload_ollama_models(dry_run=False, base_url=base)
        assert len(applied) == 1 and applied[0].status == "applied"
        assert calls == [("/api/generate", {"model": "qwen2.5:7b", "keep_alive": 0})]
    finally:
        srv.shutdown()


def test_clean_vram_dry_run_and_disabled_boost():
    rep = clean_vram(dry_run=True, include_ollama=False, include_wallpaper=True, include_zombies=False)
    assert rep.dry_run is True
    assert rep.net_freed_mb == 0.0

    with boost_context(enabled=False) as b:
        assert b is None
