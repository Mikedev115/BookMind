import http.client
import json
import time
from typing import Generator, List, Optional

from core.llm.shared.base import BaseLLMClient
from core.llm.shared.response import LLMResponse, LLMStreamChunk
from core.llm.shared.types import GenerationConfig, Message
from core.llm.llamacpp.config import llamacpp_config


class LlamaCppClient(BaseLLMClient):
    """ไคลเอนต์ของ llama-server — ใช้ endpoint /v1/chat/completions แบบ OpenAI"""

    def __init__(self, model_name: Optional[str] = None):
        self.model_name = model_name or llamacpp_config.default_model
        self.cfg = llamacpp_config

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
        return {"Content-Type": "application/json"}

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
            raise RuntimeError(f"ต่อ llama-server ไม่ได้ ({self.cfg.base_url}): {e}")

        try:
            data = json.loads(body)
        except Exception:
            raise RuntimeError(f"llama-server ตอบกลับไม่ใช่ JSON ({res.status}): {body[:200]}")

        if res.status != 200 or "error" in data:
            detail = data.get("error", body) if isinstance(data, dict) else body
            raise RuntimeError(f"llama-server ตอบกลับผิดพลาด ({res.status}): {str(detail)[:300]}")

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

    def list_models(self) -> List[str]:
        """รายชื่อโมเดลที่ llama-server กำลังให้บริการ"""
        try:
            conn = self._connection()
            conn.request("GET", self._url("/v1/models"), headers=self._headers())
            res = conn.getresponse()
            data = json.loads(res.read().decode())
            return sorted(m["id"] for m in data.get("data", []) if m.get("id"))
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
