"""
เทส client ของชั้น LLM ทั้ง 3 รูปแบบ API (OpenAI Chat / OpenAI Responses / Anthropic Messages)
ผ่าน stub HTTP server ในเครื่อง — ไม่ใช้โมเดลหรืออินเทอร์เน็ตจริง

ครอบคลุม: generate ธรรมดา, stream, native tool call แบบ stream (ประกอบ arguments ที่มาเป็นชิ้น),
error -> LLMError(retryable), รายการโมเดล, หมุนคีย์, คีย์ไม่หลุดใน error

รัน:  .venv/bin/python -m pytest tests/test_llm_clients.py -q
"""
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bookmind.platform.key_manager import KeyManager
from bookmind.providers.anthropic_messages.client import AnthropicMessagesClient
from bookmind.providers.openai_chat.client import OpenAIChatClient
from bookmind.providers.openai_responses.client import OpenAIResponsesClient
from bookmind.providers.shared.tool_stream import LLMError
from bookmind.providers.shared.types import Message, ToolCall, ToolSpec

TOOL = ToolSpec(
    name="search_books",
    description="Search the library.",
    parameters={"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
)


class Stub(BaseHTTPRequestHandler):
    """เลียนแบบ 3 API — พฤติกรรมกำหนดจาก server.mode / ข้อความของผู้ใช้"""

    def log_message(self, *a):
        pass

    def _send_json(self, obj, status=200):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _sse(self, events):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for ev, data in events:
            prefix = f"event: {ev}\n" if ev else ""
            self.wfile.write(f"{prefix}data: {json.dumps(data, ensure_ascii=False)}\n\n".encode())
            self.wfile.flush()

    def do_GET(self):
        self.server.requests.append({"path": self.path, "headers": dict(self.headers), "body": None})
        if self.server.mode in ("429", "500", "overload", "401"):
            status = {"429": 429, "500": 500, "overload": 529, "401": 401}[self.server.mode]
            return self._send_json({"error": {"message": "nope key=sk-secret-123"}}, status)
        if self.path.startswith("/v1/models") or self.path == "/models":
            if "anthropic" in self.server.kind:
                return self._send_json({"data": [{"id": "claude-x", "type": "model"}, {"id": "claude-y"}]})
            return self._send_json({"data": [{"id": "stub-b"}, {"id": "models/stub-a"}]})
        self._send_json({"error": "nf"}, 404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length) or b"{}")
        self.server.requests.append({"path": self.path, "headers": dict(self.headers), "body": payload})
        mode = self.server.mode
        if mode in ("429", "500", "overload", "401"):
            status = {"429": 429, "500": 500, "overload": 529, "401": 401}[mode]
            return self._send_json({"error": {"type": "overloaded_error", "message": "boom key=sk-secret-123"}}, status)
        if mode == "429-first-key" and "bad" in (self.headers.get("Authorization", "") + self.headers.get("x-api-key", "")):
            return self._send_json({"error": {"message": "rate"}}, 429)
        want_tool = "use tool" in json.dumps(payload) and "tool_result" not in json.dumps(payload)

        if self.path == "/chat/completions":
            return self._openai_chat(payload, want_tool)
        if self.path == "/responses":
            return self._responses(payload, want_tool)
        if self.path == "/v1/messages":
            return self._anthropic(payload, want_tool)
        self._send_json({"error": "nf"}, 404)

    # ── OpenAI Chat ──
    def _openai_chat(self, p, want_tool):
        if not p.get("stream"):
            return self._send_json({
                "choices": [{"message": {"role": "assistant", "content": "สวัสดีจาก chat"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7},
            })
        if self.server.mode == "stream-error":
            return self._sse([("", {"choices": [{"delta": {"content": "x"}}]}), ("", {"error": {"type": "server_error", "message": "upstream died"}})])
        ev = []
        if want_tool:
            d = lambda tc: ("", {"choices": [{"delta": {"tool_calls": [tc]}}]})
            ev += [
                d({"index": 0, "id": "call_1", "type": "function", "function": {"name": "search_books", "arguments": ""}}),
                d({"index": 0, "function": {"arguments": '{"que'}}),
                d({"index": 0, "function": {"arguments": 'ry": "ไทย"}'}}),
                d({"index": 1, "id": "call_2", "type": "function", "function": {"name": "search_books", "arguments": '{"query":"b"}'}}),
                ("", {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}),
            ]
        else:
            ev += [("", {"choices": [{"delta": {"reasoning_content": "คิด"}}]})]
            for piece in ["สวัสดี", "จาก", " chat"]:
                ev.append(("", {"choices": [{"delta": {"content": piece}}]}))
            ev.append(("", {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}}))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for _, data in ev:
            self.wfile.write(f"data: {json.dumps(data, ensure_ascii=False)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")

    # ── OpenAI Responses ──
    def _responses(self, p, want_tool):
        if not p.get("stream"):
            return self._send_json({
                "output": [{"type": "message", "content": [{"type": "output_text", "text": "สวัสดีจาก responses"}]}],
                "usage": {"input_tokens": 2, "output_tokens": 3, "total_tokens": 5},
            })
        if want_tool:
            ev = [
                ("response.output_item.added", {"type": "response.output_item.added", "output_index": 0,
                                                "item": {"type": "function_call", "id": "fc_1", "call_id": "call_r1", "name": "search_books", "arguments": ""}}),
                ("response.function_call_arguments.delta", {"type": "response.function_call_arguments.delta", "output_index": 0, "delta": '{"quer'}),
                ("response.function_call_arguments.delta", {"type": "response.function_call_arguments.delta", "output_index": 0, "delta": 'y":"x"}'}),
                ("response.completed", {"type": "response.completed", "response": {"usage": {"input_tokens": 5, "output_tokens": 6, "total_tokens": 11}}}),
            ]
        else:
            ev = [("response.output_text.delta", {"type": "response.output_text.delta", "delta": d}) for d in ["ตอบ", "ผ่าน", " responses"]]
            ev.append(("response.completed", {"type": "response.completed", "response": {"usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}}}))
        self._sse(ev)

    # ── Anthropic ──
    def _anthropic(self, p, want_tool):
        if not p.get("stream"):
            return self._send_json({
                "content": [{"type": "text", "text": "สวัสดีจาก claude"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 4, "output_tokens": 5},
            })
        if self.server.mode == "stream-overload":
            return self._sse([("message_start", {"type": "message_start", "message": {"usage": {"input_tokens": 1}}}),
                              ("error", {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}})])
        ev = [("message_start", {"type": "message_start", "message": {"usage": {"input_tokens": 7}}})]
        if want_tool:
            ev += [
                ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
                ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ขอค้นก่อน"}}),
                ("content_block_start", {"type": "content_block_start", "index": 1, "content_block": {"type": "tool_use", "id": "toolu_1", "name": "search_books", "input": {}}}),
                ("content_block_delta", {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": ""}}),
                ("content_block_delta", {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": '{"query": "ก'}}),
                ("content_block_delta", {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": 'ข"}'}}),
                ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 9}}),
            ]
        else:
            ev += [("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking"}}),
                   ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "คิด"}})]
            for piece in ["ตอบ", "จาก", " claude"]:
                ev.append(("content_block_delta", {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": piece}}))
            ev.append(("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 3}}))
        ev.append(("message_stop", {"type": "message_stop"}))
        self._sse(ev)


@pytest.fixture
def stub():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Stub)
    server.mode = "ok"
    server.kind = ""
    server.requests = []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    server.url = f"http://127.0.0.1:{server.server_address[1]}"
    yield server
    server.shutdown()


def make(kind, stub, keys=("sk-secret-123",), model="m"):
    stub.kind = kind
    cls = {"chat": OpenAIChatClient, "responses": OpenAIResponsesClient, "anthropic": AnthropicMessagesClient}[kind]
    km = KeyManager(list(keys), "t") if keys else None
    return cls(provider_id=f"stub-{kind}", base_url=stub.url, model_name=model, key_manager=km, timeout=5)


KINDS = ["chat", "responses", "anthropic"]
USER = [Message(role="system", content="sys"), Message(role="user", content="ทดสอบ")]
TOOL_USER = [Message(role="system", content="sys"), Message(role="user", content="please use tool")]


def collect(gen):
    return list(gen)


# ── plain generate ──
@pytest.mark.parametrize("kind,expected", [("chat", "สวัสดีจาก chat"), ("responses", "สวัสดีจาก responses"), ("anthropic", "สวัสดีจาก claude")])
def test_generate(kind, expected, stub):
    r = make(kind, stub).generate(USER)
    assert r.text == expected
    assert r.usage["total_tokens"] > 0
    assert r.provider == f"stub-{kind}"


# ── streaming text ──
@pytest.mark.parametrize("kind,expected", [("chat", "สวัสดีจาก chat"), ("responses", "ตอบผ่าน responses"), ("anthropic", "ตอบจาก claude")])
def test_generate_stream_and_chat_stream_text(kind, expected, stub):
    client = make(kind, stub)
    assert "".join(c.text for c in client.generate_stream(USER)) == expected
    chunks = collect(client.chat_stream(USER, [TOOL]))
    assert "".join(c.text for c in chunks if c.kind == "text") == expected
    assert chunks[-1].kind == "finish" and chunks[-1].finish_reason == "stop"
    assert not [c for c in chunks if c.kind == "tool_call"]


def test_reasoning_chunks_are_separate(stub):
    chat = collect(make("chat", stub).chat_stream(USER, []))
    assert "".join(c.text for c in chat if c.kind == "reasoning") == "คิด"
    claude = collect(make("anthropic", stub).chat_stream(USER, []))
    assert "".join(c.text for c in claude if c.kind == "reasoning") == "คิด"


# ── native tool calls (assemble partial arguments) ──
def test_openai_chat_tool_calls_assembled(stub):
    chunks = collect(make("chat", stub).chat_stream(TOOL_USER, [TOOL]))
    calls = [c.tool_call for c in chunks if c.kind == "tool_call"]
    assert [(c.id, c.name, c.arguments) for c in calls] == [
        ("call_1", "search_books", {"query": "ไทย"}),
        ("call_2", "search_books", {"query": "b"}),
    ]
    assert chunks[-1].finish_reason == "tool_calls"
    sent = stub.requests[-1]["body"]
    assert sent["tools"][0]["function"]["name"] == "search_books" and sent["stream"] is True


def test_responses_tool_calls_assembled(stub):
    chunks = collect(make("responses", stub).chat_stream(TOOL_USER, [TOOL]))
    calls = [c.tool_call for c in chunks if c.kind == "tool_call"]
    assert len(calls) == 1 and calls[0].id == "call_r1" and calls[0].arguments == {"query": "x"}
    assert chunks[-1].finish_reason == "tool_calls" and chunks[-1].usage["total_tokens"] == 11
    sent = stub.requests[-1]["body"]
    assert sent["tools"][0]["name"] == "search_books" and sent["instructions"] == "sys"


def test_anthropic_tool_calls_assembled(stub):
    chunks = collect(make("anthropic", stub).chat_stream(TOOL_USER, [TOOL]))
    assert "".join(c.text for c in chunks if c.kind == "text") == "ขอค้นก่อน"
    calls = [c.tool_call for c in chunks if c.kind == "tool_call"]
    assert len(calls) == 1 and calls[0].id == "toolu_1" and calls[0].arguments == {"query": "กข"}
    assert chunks[-1].finish_reason == "tool_calls" and chunks[-1].usage["prompt_tokens"] == 7
    sent = stub.requests[-1]["body"]
    assert sent["tools"][0]["input_schema"]["properties"]["query"] and sent["system"] == "sys"
    assert sent["max_tokens"] > 0


def test_tool_results_are_sent_back_in_each_format(stub):
    call = ToolCall(id="c1", name="search_books", arguments={"query": "q"})
    transcript = TOOL_USER + [
        Message(role="assistant", content="", tool_calls=[call]),
        Message(role="tool", content="RESULT-1", tool_call_id="c1", name="search_books"),
    ]
    for kind in KINDS:
        collect(make(kind, stub).chat_stream(transcript, [TOOL]))
        body = json.dumps(stub.requests[-1]["body"])
        assert "RESULT-1" in body and "c1" in body
    # Anthropic: tool_result อยู่ใน user turn
    last = stub.requests[-1]["body"]["messages"][-1]
    assert last["role"] == "user" and last["content"][0]["type"] == "tool_result"


# ── errors -> LLMError(retryable) ──
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("mode,retryable", [("429", True), ("500", True), ("overload", True), ("401", False)])
def test_http_errors_become_llm_error(kind, mode, retryable, stub):
    stub.mode = mode
    client = make(kind, stub)
    with pytest.raises(LLMError) as e:
        collect(client.chat_stream(USER, [TOOL]))
    assert e.value.retryable is retryable
    assert "sk-secret-123" not in str(e.value)  # คีย์ไม่หลุดในข้อความ error
    with pytest.raises(LLMError) as e2:
        client.generate(USER)
    assert e2.value.retryable is retryable


@pytest.mark.parametrize("kind", KINDS)
def test_connection_refused_is_retryable(kind, stub):
    client = make(kind, stub)
    client.base_url = "http://127.0.0.1:1"
    with pytest.raises(LLMError) as e:
        collect(client.chat_stream(USER, []))
    assert e.value.retryable is True


def test_error_inside_stream_is_retryable_and_not_in_text(stub):
    stub.mode = "stream-error"
    out = []
    with pytest.raises(LLMError) as e:
        for c in make("chat", stub).chat_stream(USER, []):
            out.append(c)
    assert e.value.retryable is True
    assert all("upstream died" not in c.text for c in out)

    stub.mode = "stream-overload"
    with pytest.raises(LLMError) as e:
        collect(make("anthropic", stub).chat_stream(USER, []))
    assert e.value.retryable is True


def test_missing_model_is_a_clear_non_retryable_error(stub):
    with pytest.raises(LLMError) as e:
        collect(make("chat", stub, model=None).chat_stream(USER, []))
    assert e.value.retryable is False


# ── model listing ──
def test_list_models(stub):
    assert make("chat", stub).fetch_models() == ["stub-b", "stub-a"]  # "models/" ถูกตัด
    assert make("chat", stub).list_models() == ["stub-a", "stub-b"]
    assert make("anthropic", stub).fetch_models() == ["claude-x", "claude-y"]
    assert "limit=" in stub.requests[-1]["path"]
    stub.mode = "429"
    assert make("chat", stub).list_models() == []  # list_models ไม่โยน
    with pytest.raises(LLMError):
        make("chat", stub).fetch_models()


# ── auth headers + key rotation ──
def test_auth_headers(stub):
    make("chat", stub).generate(USER)
    assert stub.requests[-1]["headers"]["Authorization"] == "Bearer sk-secret-123"
    make("anthropic", stub).generate(USER)
    h = stub.requests[-1]["headers"]
    assert h["x-api-key"] == "sk-secret-123" and h["anthropic-version"]
    make("chat", stub, keys=None).generate(USER)
    assert "Authorization" not in stub.requests[-1]["headers"]


def test_keys_rotate_round_robin(stub):
    client = make("chat", stub, keys=("k1", "k2", "k3"))
    for _ in range(4):
        client.generate(USER)
    used = [r["headers"]["Authorization"] for r in stub.requests]
    assert used == ["Bearer k1", "Bearer k2", "Bearer k3", "Bearer k1"]


def test_rate_limited_key_falls_over_to_next_key(stub):
    stub.mode = "429-first-key"
    client = make("chat", stub, keys=("bad-key", "good-key"))
    assert client.generate(USER).text == "สวัสดีจาก chat"
    used = [r["headers"]["Authorization"] for r in stub.requests]
    assert used == ["Bearer bad-key", "Bearer good-key"]


def test_anthropic_base_url_with_v1_suffix(stub):
    client = make("anthropic", stub)
    client.base_url = stub.url + "/v1"
    assert client.generate(USER).text == "สวัสดีจาก claude"
    assert stub.requests[-1]["path"] == "/v1/messages"
