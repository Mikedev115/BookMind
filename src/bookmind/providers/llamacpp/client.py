import http.client
import json
import time
from typing import Generator, List, Optional

from bookmind.providers.shared.base import BaseLLMClient
from bookmind.providers.shared.response import LLMResponse, LLMStreamChunk
from bookmind.providers.shared.types import GenerationConfig, Message, ToolCall, ToolSpec
from bookmind.providers.shared.tool_stream import (
    LLMError,
    StepChunk,
    TextStreamParser,
    new_call_id,
    parse_arguments,
)
from bookmind.providers.llamacpp.config import llamacpp_config


_RETRYABLE = (408, 425, 429, 500, 502, 503, 504, 529)


class LlamaCppClient(BaseLLMClient):
    """ไคลเอนต์ของ llama-server — ใช้ endpoint /v1/chat/completions แบบ OpenAI"""

    def __init__(self, model_name: Optional[str] = None, base_url: Optional[str] = None, key_manager=None):
        self.model_name = model_name or llamacpp_config.default_model
        self.provider_id = "llamacpp"
        self.cfg = llamacpp_config
        # base_url จาก registry ต่างจาก env → ใช้สำเนา config ที่ชี้ไปที่อยู่นั้น (ค่า LLAMACPP_* อื่นคงเดิม)
        if base_url and base_url.rstrip("/") != llamacpp_config.base_url.rstrip("/"):
            self.cfg = llamacpp_config.with_base_url(base_url)
        self.keys = key_manager  # llama-server --api-key (ถ้าตั้ง)

    # ── helpers ──────────────────────────────────
    def _connection(self):
        cls = (
            http.client.HTTPSConnection
            if self.cfg.scheme == "https"
            else http.client.HTTPConnection
        )
        return cls(self.cfg.host, self.cfg.port, timeout=self.cfg.timeout)

    def _url(self, path: str) -> str:
        return f"{self.cfg.path_prefix}{path}"

    def _headers(self):
        h = {"Content-Type": "application/json"}
        key = self.keys.get_key() if self.keys else None
        if key:
            h["Authorization"] = f"Bearer {key}"
        return h

    def _prepare_messages(self, messages: List[Message]):
        return [{"role": m.role, "content": m.content} for m in messages]

    def _payload(self, messages: List[Message], config: Optional[GenerationConfig], stream: bool):
        return {
            "model": self.model_name,
            "messages": self._prepare_messages(messages),
            "temperature": config.temperature if config else self.cfg.temperature,
            "max_tokens": config.max_tokens if config else self.cfg.max_tokens,
            "stream": stream,
        }

    # ── public API ───────────────────────────────
    def generate(
        self,
        messages: List[Message],
        config: Optional[GenerationConfig] = None,
    ) -> LLMResponse:
        payload = self._payload(messages, config, stream=False)
        start_time = time.perf_counter()

        try:
            conn = self._connection()
            conn.request(
                "POST",
                self._url("/v1/chat/completions"),
                json.dumps(payload),
                self._headers(),
            )
            res = conn.getresponse()
            body = res.read().decode()
        except Exception as e:
            raise LLMError(f"ต่อ llama-server ไม่ได้ ({self.cfg.base_url}): {e}", retryable=True)

        try:
            data = json.loads(body)
        except Exception:
            raise LLMError(
                f"llama-server ตอบกลับไม่ใช่ JSON ({res.status}): {body[:200]}",
                retryable=res.status in _RETRYABLE,
            )

        if res.status != 200 or "error" in data:
            detail = data.get("error", body) if isinstance(data, dict) else body
            raise LLMError(
                f"llama-server ตอบกลับผิดพลาด ({res.status}): {str(detail)[:300]}",
                retryable=res.status in _RETRYABLE,
            )

        latency_ms = (time.perf_counter() - start_time) * 1000
        usage = data.get("usage") or {}

        return LLMResponse(
            text=data["choices"][0]["message"]["content"],
            model_name=self.model_name,
            provider="llamacpp",
            latency_ms=latency_ms,
            usage={
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
                "total_tokens": usage.get("total_tokens", 0),
            },
            raw_response=data,
        )

    def generate_stream(
        self,
        messages: List[Message],
        config: Optional[GenerationConfig] = None,
    ) -> Generator[LLMStreamChunk, None, None]:
        payload = self._payload(messages, config, stream=True)

        try:
            conn = self._connection()
            conn.request(
                "POST",
                self._url("/v1/chat/completions"),
                json.dumps(payload),
                self._headers(),
            )
            res = conn.getresponse()
            if res.status != 200:
                detail = res.read().decode()[:300]
                yield LLMStreamChunk(
                    text=f"\n⚠️ llama-server error ({res.status}): {detail}", is_last=True
                )
                return

            for raw_line in res:
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line or not line.startswith("data:"):
                    continue
                chunk = line[5:].strip()
                if chunk == "[DONE]":
                    break
                try:
                    obj = json.loads(chunk)
                except Exception:
                    continue
                if obj.get("error"):
                    yield LLMStreamChunk(
                        text=f"\n⚠️ llama-server: {obj['error']}", is_last=True
                    )
                    return
                for choice in obj.get("choices", []):
                    piece = (choice.get("delta") or {}).get("content")
                    if piece:
                        yield LLMStreamChunk(text=piece)
        except Exception as e:
            yield LLMStreamChunk(text=f"\n❌ ต่อ llama-server ไม่ได้: {e}", is_last=True)

    # ── tool calling ─────────────────────────────
    def _native_messages(self, messages: List[Message]):
        out = []
        for m in messages:
            if m.role == "assistant" and m.tool_calls:
                out.append({
                    "role": "assistant",
                    "content": m.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                            },
                        }
                        for tc in m.tool_calls
                    ],
                })
            elif m.role == "tool":
                out.append({"role": "tool", "tool_call_id": m.tool_call_id or "", "content": m.content})
            else:
                out.append({"role": m.role, "content": m.content})
        return out

    def _chat_payload(self, messages, tools, config):
        payload = {
            "model": self.model_name,
            "messages": self._native_messages(messages),
            "temperature": config.temperature if config else self.cfg.temperature,
            "max_tokens": config.max_tokens if config else self.cfg.max_tokens,
            "stream": True,
            "tools": [
                {"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.parameters}}
                for t in tools
            ],
        }
        if self.cfg.enable_thinking in ("true", "false"):
            payload["chat_template_kwargs"] = {"enable_thinking": self.cfg.enable_thinking == "true"}
        return payload

    def chat_stream(
        self,
        messages: List[Message],
        tools: Optional[List[ToolSpec]] = None,
        config: Optional[GenerationConfig] = None,
    ) -> Generator[StepChunk, None, None]:
        tools = tools or []
        mode = self.cfg.native_tools
        # ไม่มี tool (เช่น step สุดท้าย) หรือสั่งปิด native → ใช้เส้นทางสำรองซึ่งเข้ากับทุกเทมเพลต
        if not tools or mode == "false":
            yield from super().chat_stream(messages, tools, config)
            return

        emitted = False
        try:
            for chunk in self._native_chat_stream(messages, tools, config):
                emitted = True
                yield chunk
            return
        except LLMError as e:
            # server ไม่ได้เปิด --jinja มักตอบ 4xx/5xx ตั้งแต่ต้น — ถอยไปโปรโตคอลสำรองถ้ายังไม่เคยส่งอะไรออกไป
            if mode == "true" or emitted or e.retryable:
                raise
        yield from super().chat_stream(messages, tools, config)

    def _native_chat_stream(self, messages, tools, config):
        payload = self._chat_payload(messages, tools, config)
        try:
            conn = self._connection()
            conn.request("POST", self._url("/v1/chat/completions"), json.dumps(payload), self._headers())
            res = conn.getresponse()
        except Exception as e:
            raise LLMError(f"ต่อ llama-server ไม่ได้ ({self.cfg.base_url}): {e}", retryable=True)

        if res.status != 200:
            detail = res.read().decode(errors="ignore")[:300]
            raise LLMError(f"llama-server error ({res.status}): {detail}", retryable=res.status in _RETRYABLE)

        parser = TextStreamParser(parse_tool_calls=False)  # native: tool call มาทาง delta.tool_calls
        calls = {}  # index -> {"id","name","args"}
        finish = None
        usage = None
        try:
            for raw_line in res:
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except Exception:
                    continue
                if obj.get("error"):
                    raise LLMError(f"llama-server: {obj['error']}")
                if obj.get("usage"):
                    u = obj["usage"]
                    usage = {
                        "prompt_tokens": u.get("prompt_tokens", 0),
                        "completion_tokens": u.get("completion_tokens", 0),
                        "total_tokens": u.get("total_tokens", 0),
                    }
                for choice in obj.get("choices", []):
                    delta = choice.get("delta") or {}
                    if delta.get("reasoning_content"):
                        yield StepChunk(kind="reasoning", text=delta["reasoning_content"])
                    if delta.get("content"):
                        for kind, text in parser.feed(delta["content"]):
                            yield StepChunk(kind=kind, text=text)
                    for tc in delta.get("tool_calls") or []:
                        slot = calls.setdefault(tc.get("index", 0), {"id": "", "name": "", "args": ""})
                        if tc.get("id"):
                            slot["id"] = tc["id"]
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            slot["name"] += fn["name"]
                        if fn.get("arguments"):
                            slot["args"] += fn["arguments"]
                    if choice.get("finish_reason"):
                        finish = choice["finish_reason"]
        except LLMError:
            raise
        except Exception as e:
            raise LLMError(f"อ่านสตรีมจาก llama-server ไม่สำเร็จ: {e}", retryable=True)

        for kind, text in parser.finish():
            yield StepChunk(kind=kind, text=text)
        for idx in sorted(calls):
            slot = calls[idx]
            args, raw = parse_arguments(slot["args"])
            yield StepChunk(
                kind="tool_call",
                tool_call=ToolCall(id=slot["id"] or new_call_id(), name=slot["name"], arguments=args, raw_arguments=raw),
            )
        if calls:
            finish = "tool_calls"
        yield StepChunk(kind="finish", finish_reason=finish or "stop", usage=usage)

    def fetch_models(self) -> List[str]:
        """รายชื่อโมเดลที่ llama-server กำลังให้บริการ (โยน LLMError เมื่อถามไม่ได้)"""
        try:
            conn = self._connection()
            conn.request("GET", self._url("/v1/models"), headers=self._headers())
            res = conn.getresponse()
            body = res.read().decode()
        except Exception as e:
            raise LLMError(f"ต่อ llama-server ไม่ได้ ({self.cfg.base_url}): {e}", retryable=True)
        if res.status != 200:
            raise LLMError(f"llama-server /v1/models ตอบ {res.status}: {body[:200]}", retryable=res.status in _RETRYABLE)
        try:
            data = json.loads(body)
            return sorted(m["id"] for m in data.get("data", []) if m.get("id"))
        except Exception:
            raise LLMError("llama-server ตอบรายชื่อโมเดลในรูปแบบที่อ่านไม่ได้")

    def list_models(self) -> List[str]:
        try:
            return self.fetch_models()
        except Exception:
            return []

    def is_available(self) -> bool:
        """เช็กว่าเปิด llama-server อยู่ไหม"""
        try:
            conn = self._connection()
            conn.request("GET", self._url("/health"), headers=self._headers())
            return conn.getresponse().status == 200
        except Exception:
            return False
