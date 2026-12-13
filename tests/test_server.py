"""Tests for `gpudoc serve` zero-dependency Web Cockpit HTTP server."""

import json
import threading
import urllib.error
import urllib.request

from gpudoc.server import create_server


def test_server_endpoints_and_token_auth():
    httpd, stop_ev, thread = create_server(host="127.0.0.1", port=0, token="secret123", lang="zh", poll_interval_s=0.5)
    srv_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    srv_thread.start()
    port = httpd.server_address[1]
    base = f"http://127.0.0.1:{port}"
    try:
        # HTML root is served
        with urllib.request.urlopen(f"{base}/") as resp:
            assert resp.status == 200
            html_body = resp.read().decode("utf-8")
            assert "gpudoc serve" in html_body
            assert '"zh"' in html_body
            assert "latestStatus" not in html_body
            assert "LAST_DATA.gpus" in html_body

        # Unauthorized API call returns 401
        try:
            urllib.request.urlopen(f"{base}/api/status")
            raise AssertionError("Expected 401 Unauthorized")
        except urllib.error.HTTPError as err:
            assert err.code == 401

        # Authorized health + status calls return 200 JSON
        req = urllib.request.Request(f"{base}/api/health", headers={"Authorization": "Bearer secret123"})
        with urllib.request.urlopen(req) as resp:
            assert resp.status == 200
            health = json.loads(resp.read().decode("utf-8"))
            assert health["status"] == "ok"
            assert health["version"] == "1.0.0"

        with urllib.request.urlopen(f"{base}/api/status?token=secret123") as resp:
            assert resp.status == 200
            st = json.loads(resp.read().decode("utf-8"))
            assert "gpus" in st and "history" in st and len(st["history"]) >= 1
            assert "history_by_gpu" in st and "0" in st["history_by_gpu"]

        # Clean POST with dry_run=true works safely
        clean_req = urllib.request.Request(
            f"{base}/api/clean",
            data=json.dumps({"dry_run": True}).encode("utf-8"),
            headers={"Authorization": "Bearer secret123", "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(clean_req) as resp:
            assert resp.status == 200
            clean_res = json.loads(resp.read().decode("utf-8"))
            assert clean_res["dry_run"] is True
    finally:
        stop_ev.set()
        httpd.shutdown()
        httpd.server_close()
        srv_thread.join(timeout=1.5)
        thread.join(timeout=1.5)
