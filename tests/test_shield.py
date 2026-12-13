"""Tests for `gpudoc shield` overnight airbag, crash dump, and multi-provider webhooks."""

import http.server
import json
import sys
import threading
from pathlib import Path

from gpudoc.shield import build_webhook_payload, detect_webhook_provider, run_shielded


def test_webhook_provider_payload_formats():
    assert detect_webhook_provider("https://open.feishu.cn/open-apis/bot/v2/hook/abc") == "feishu"
    assert detect_webhook_provider("https://oapi.dingtalk.com/robot/send?access_token=xyz") == "dingtalk"
    assert detect_webhook_provider("https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=123") == "wecom"
    assert detect_webhook_provider("https://discord.com/api/webhooks/1/2") == "discord"
    assert detect_webhook_provider("https://hooks.slack.com/services/a/b/c") == "slack"

    feishu = build_webhook_payload("https://open.feishu.cn/hook/1", "Title", "Body")
    assert feishu["msg_type"] == "text" and "Body" in feishu["content"]["text"]

    ding = build_webhook_payload("https://oapi.dingtalk.com/robot/send", "Title", "Body")
    assert ding["msgtype"] == "text" and "Body" in ding["text"]["content"]

    disc = build_webhook_payload("https://discord.com/api/webhooks/1/2", "Title", "Body")
    assert "Body" in disc["content"]


def test_run_shielded_crash_dump_and_webhook(tmp_path: Path):
    received: list[dict] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0") or 0)
            received.append(json.loads(self.rfile.read(ln).decode("utf-8")))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")

    srv = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    try:
        failing = tmp_path / "fail.py"
        failing.write_text("import sys; sys.exit(2)\n", encoding="utf-8")
        rep = run_shielded(
            [sys.executable, str(failing)],
            webhook_url=f"http://127.0.0.1:{port}/hook",
            dump_dir=str(tmp_path),
            poll_interval_s=0.2,
        )
    finally:
        srv.shutdown()
        srv.server_close()

    assert rep.exit_code == 2
    assert rep.dump_path and Path(rep.dump_path).is_file()
    assert rep.webhook_status == "HTTP 200"
    assert len(received) == 1
    assert "gpudoc shield: CRASHED" in received[0]["title"]
