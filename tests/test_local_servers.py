"""
เทสต์สถานะเซิร์ฟเวอร์ local (core/llm/local.py) และ GET /api/local-servers
ใช้เซิร์ฟเวอร์จำลองในเครื่อง ไม่ต้องมีโมเดลหรือเซิร์ฟเวอร์จริง
รัน:  .venv/bin/python -m pytest tests/test_local_servers.py -q
"""
import json
import os
import socket
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bookmind.providers import local
from test_llm_clients import stub  # noqa: F401  (fixture ที่ env ต้องใช้)
from test_llm_registry_api import env  # noqa: F401  (fixture)


@pytest.fixture
def serve():
    """เรียก start(respond) → base URL · respond(path, payload) -> (status, text, content_type)"""
    servers, calls = [], []

    def start(respond):
        class H(BaseHTTPRequestHandler):
            def _answer(self, payload=None):
                calls.append(self.path)
                status, text, ctype = respond(self.path, payload)
                data = text.encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self._answer()

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(n) if n else b"{}"
                try:
                    payload = json.loads(raw.decode("utf-8"))
                except Exception:
                    payload = {}
                self._answer(payload)

            def log_message(self, *a):
                pass

        srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        servers.append(srv)
        return f"http://127.0.0.1:{srv.server_address[1]}"

    yield start, calls
    for s in servers:
        s.shutdown()


def _closed_port_url():
    """พอร์ตที่ไม่มีใครฟัง — จองแล้วปล่อยทันที"""
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return f"http://127.0.0.1:{port}"


def test_probe_absent_when_nothing_listens():
    local.forget()
    st = local.probe("ollama", _closed_port_url())
    assert st["running"] is False and st["reason"] == "absent"
    assert "ยังไม่ได้เปิด" in st["error"]


def test_probe_ollama_lists_models_and_drops_embeddings(serve):
    start, _ = serve

    def respond(path, payload):
        if path == "/api/tags":
            body = {"models": [
                {"name": "qwen3:4b", "size": 3_000_000_000, "digest": "d1", "details": {"family": "qwen3"}},
                {"name": "nomic-embed-text", "size": 1000, "digest": "d2", "details": {}},
            ]}
            return 200, json.dumps(body), "application/json"
        if path == "/api/show":
            caps = ["embedding"] if payload.get("model") == "nomic-embed-text" else ["completion", "tools"]
            info = {"qwen3.context_length": 32768} if payload.get("model") == "qwen3:4b" else {}
            return 200, json.dumps({"capabilities": caps, "model_info": info}), "application/json"
        return 404, "{}", "application/json"

    base = start(respond)
    local.forget()
    st = local.probe("ollama", base)
    assert st["running"] is True and st["reason"] == ""
    by = {m["id"]: m for m in st["models"]}
    assert by["qwen3:4b"]["chat"] is True
    assert by["qwen3:4b"]["tools"] is True
    assert by["qwen3:4b"]["ctx"] == 32768
    assert by["nomic-embed-text"]["chat"] is False  # capabilities บอกว่าเป็นตัวฝังเวกเตอร์


def test_probe_openai_style_server_filters_by_name(serve):
    start, _ = serve

    def respond(path, payload):
        if path.endswith("/models"):
            return 200, json.dumps({"data": [{"id": "stub-a"}, {"id": "bge-m3"}]}), "application/json"
        return 404, "{}", "application/json"

    base = start(respond)
    local.forget()
    st = local.probe("llamacpp", base)
    assert st["running"] is True
    by = {m["id"]: m for m in st["models"]}
    assert by["stub-a"]["chat"] is True
    assert by["bge-m3"]["chat"] is False  # ชื่อบอกบทบาท ไม่ใช่โมเดลตอบแชต


def test_probe_reports_other_program_on_port(serve):
    start, _ = serve
    base = start(lambda path, payload: (200, "<html>dev server อื่น</html>", "text/html"))
    local.forget()
    st = local.probe("llamacpp", base)
    assert st["running"] is False and st["reason"] == "other"
    assert "โปรแกรมอื่น" in st["error"]


def test_health_url_does_not_double_v1():
    assert local.health_url("lmstudio", "http://localhost:1234/v1") == "http://localhost:1234/v1/models"
    assert local.health_url("lmstudio", "http://localhost:1234") == "http://localhost:1234/v1/models"
    assert local.health_url("ollama", "http://localhost:11434/") == "http://localhost:11434/api/tags"


def test_pick_model_prefers_tool_capable_chat_model():
    state = {"models": [
        {"id": "nomic-embed-text", "chat": False, "tools": None},
        {"id": "llama3:8b", "chat": True, "tools": False},
        {"id": "qwen3:4b", "chat": True, "tools": True},
    ]}
    assert local.pick_model(state) == "qwen3:4b"
    assert local.pick_model(state, "llama3:8b") == "llama3:8b"
    assert local.pick_model({"models": [{"id": "nomic-embed-text", "chat": False}]}) == ""


def test_probe_caches_result_and_force_refetches(serve):
    start, calls = serve
    base = start(lambda path, payload: (200, json.dumps({"data": []}), "application/json"))
    local.forget()
    local.probe("lmstudio", base)
    first = len(calls)
    local.probe("lmstudio", base)
    assert len(calls) == first  # ภายใน 15 วิ ไม่ถามซ้ำ
    local.probe("lmstudio", base, force=True)
    assert len(calls) > first


def test_local_servers_endpoint(env):  # noqa: F811
    _, client, _ = env
    rows = client.get("/api/local-servers").json()
    assert [r["id"] for r in rows] == ["llamacpp", "ollama", "lmstudio"]
    by = {r["id"]: r for r in rows}
    assert by["ollama"]["logo"] == "ollama" and "ollama pull" in by["ollama"]["hint"]
    assert by["lmstudio"]["logo"] == "lmstudio" and "LM Studio" in by["lmstudio"]["hint"]
    assert by["lmstudio"]["base_url"] == "http://localhost:1234/v1"
    for r in rows:
        assert set(r) >= {"id", "name", "base_url", "running", "reason", "error", "hint", "site", "logo", "models"}
