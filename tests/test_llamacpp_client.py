"""
เทสไคลเอนต์ llamacpp โดยไม่ต้องใช้โมเดลจริง

เปิด HTTP stub เลียนแบบ llama-server (/health, /v1/models, /v1/chat/completions
ทั้งแบบ stream และไม่ stream) แล้วยิงผ่าน LlamaCppClient ตรวจว่าถอดข้อความได้ถูก

รัน:  .venv/bin/python -m pytest tests/ -q
หรือ: .venv/bin/python tests/test_llamacpp_client.py
"""
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class StubLlamaServer(BaseHTTPRequestHandler):
    """เลียนแบบ llama-server เฉพาะ endpoint ที่ไคลเอนต์เรียก"""

    def log_message(self, *args):
        pass

    def _json(self, payload, status=200):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._json({"status": "ok"})
        elif self.path == "/v1/models":
            self._json({"data": [{"id": "qwen-local"}, {"id": "stub-model"}]})
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self._json({"error": "not found"}, 404)
            return

        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length) or b"{}")

        if not payload.get("stream"):
            self._json(
                {
                    "choices": [{"message": {"role": "assistant", "content": "สวัสดีจาก stub"}}],
                    "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
                }
            )
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for piece in ["สวัสดี", "จาก", " stub"]:
            chunk = {"choices": [{"delta": {"content": piece}}]}
            self.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode())
            self.wfile.flush()
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


def start_stub():
    server = HTTPServer(("127.0.0.1", 0), StubLlamaServer)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, server.server_address[1]


def main():
    server, port = start_stub()
    base_url = f"http://127.0.0.1:{port}"

    # ต้องตั้งค่าก่อน import ไคลเอนต์ เพราะ config อ่าน env ตอน import
    os.environ["LLAMACPP_BASE_URL"] = base_url
    from bookmind.providers.llamacpp.client import LlamaCppClient
    from bookmind.providers.llamacpp.config import llamacpp_config
    from bookmind.providers.shared.types import Message

    llamacpp_config.base_url = base_url
    llamacpp_config.host = "127.0.0.1"
    llamacpp_config.port = port
    llamacpp_config.scheme = "http"
    llamacpp_config.path_prefix = ""

    client = LlamaCppClient()
    messages = [Message(role="user", content="ทดสอบ")]

    assert client.is_available() is True, "health check ควรได้ True"
    assert client.list_models() == ["qwen-local", "stub-model"], client.list_models()

    response = client.generate(messages)
    assert response.text == "สวัสดีจาก stub", response.text
    assert response.usage["total_tokens"] == 18, response.usage

    streamed = "".join(chunk.text for chunk in client.generate_stream(messages))
    assert streamed == "สวัสดีจาก stub", streamed

    # ไม่มีเซิร์ฟเวอร์ -> ต้องคืนค่าเท็จ ไม่ใช่โยน exception
    client.cfg.port = 1
    assert client.is_available() is False

    server.shutdown()
    print("OK: llamacpp client ผ่านทุกข้อ (health, models, generate, stream)")


if __name__ == "__main__":
    time.sleep(0)
    main()
