"""
HTTP plumbing ที่ใช้ร่วมกันของ client แบบ HTTP ทุกรูปแบบ (OpenAI Chat / OpenAI Responses / Anthropic Messages)

- หมุนคีย์แบบ round-robin และลองคีย์ถัดไปเมื่อโดน 401/403/429
- แปลงทุกความล้มเหลว (timeout, ต่อไม่ได้, สตรีมขาด, 429, 5xx, overload) เป็น LLMError(retryable=...)
- ข้อความ error ที่คนอ่านเป็นภาษาไทย; ไม่เคยปนอยู่ในข้อความคำตอบ
- ไม่ฝังชื่อโมเดล/เวอร์ชัน API/รายชื่อโมเดล — ถามจาก provider ตอนใช้งาน
"""
import json
import re
import time
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional, Tuple

import httpx

from bookmind.platform.key_manager import KeyManager
from bookmind.providers.shared.base import BaseLLMClient
from bookmind.providers.shared.response import LLMResponse, LLMStreamChunk
from bookmind.providers.shared.tool_stream import LLMError, StepChunk, strip_think
from bookmind.providers.shared.types import GenerationConfig, Message, ToolSpec

# สถานะ HTTP ที่แปลว่า "ลองใหม่ได้" (timeout / rate limit / server ล่ม / overload)
RETRYABLE_STATUS = {408, 425, 429, 500, 502, 503, 504, 520, 521, 522, 523, 524, 529}
# สถานะที่ควรลองคีย์ถัดไปก่อน (ถ้ามีหลายคีย์)
KEY_ROTATE_STATUS = {401, 403, 429}
# ชนิด error ที่ provider ส่งมาในสตรีม/ตัว body แล้วแปลว่าชั่วคราว
_TRANSIENT_ERROR_TYPES = (
    "overloaded", "rate_limit", "rate limit", "server_error", "api_error", "timeout",
    "unavailable", "temporarily", "try again", "capacity", "too many requests",
)


def is_transient_error_text(text: str) -> bool:
    low = (text or "").lower()
    return any(h in low for h in _TRANSIENT_ERROR_TYPES)


def extract_error_detail(body: str) -> str:
    """ดึงข้อความ error จาก body ของ provider (รองรับ OpenAI / Anthropic / Gemini / ข้อความล้วน)"""
    body = (body or "").strip()
    if not body:
        return ""
    try:
        data = json.loads(body)
    except Exception:
        return body[:300]
    if isinstance(data, list) and data:
        data = data[0]
    if isinstance(data, dict):
        err = data.get("error", data.get("message", data))
        if isinstance(err, dict):
            msg = err.get("message") or err.get("type") or json.dumps(err, ensure_ascii=False)
            typ = err.get("type") or err.get("status") or ""
            return f"{typ}: {msg}"[:300] if typ and typ not in str(msg) else str(msg)[:300]
        return str(err)[:300]
    return str(data)[:300]


def parse_model_ids(data: Any) -> List[str]:
    """ดึงรายชื่อโมเดลจาก response ของ /models (OpenAI/Anthropic: data[].id · Gemini/Ollama: models[].name)"""
    items: Any = data
    if isinstance(data, dict):
        items = data.get("data", data.get("models", []))
    out: List[str] = []
    for it in items or []:
        if isinstance(it, str):
            mid = it
        elif isinstance(it, dict):
            mid = it.get("id") or it.get("name") or it.get("model") or ""
        else:
            continue
        mid = str(mid).strip()
        if mid.startswith("models/"):  # Gemini ใส่คำนำหน้านี้
            mid = mid[len("models/"):]
        if mid and mid not in out:
            out.append(mid)
    return out


def iter_sse(resp: httpx.Response) -> Iterator[Tuple[str, str]]:
    """อ่าน Server-Sent Events -> (event, data) — สตรีมขาดกลางทางโยน LLMError(retryable)"""
    event = ""
    data_lines: List[str] = []
    try:
        for raw in resp.iter_lines():
            line = raw.rstrip("\r")
            if not line:
                if data_lines:
                    yield event or "message", "\n".join(data_lines)
                event, data_lines = "", []
                continue
            if line.startswith(":"):
                continue
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].lstrip(" "))
        if data_lines:
            yield event or "message", "\n".join(data_lines)
    except httpx.HTTPError as e:
        raise connection_error(e, "สตรีมจากโมเดลขาดกลางทาง") from e


def connection_error(e: Exception, label: str) -> LLMError:
    """แปลง exception ของ httpx เป็น LLMError — ทุกกรณีของเครือข่ายถือว่า retry ได้"""
    if isinstance(e, httpx.TimeoutException):
        return LLMError(f"{label}: หมดเวลารอการตอบกลับ (timeout)", retryable=True)
    if isinstance(e, httpx.UnsupportedProtocol) or isinstance(e, httpx.InvalidURL):
        return LLMError(f"{label}: Base URL ไม่ถูกต้อง ({e})", retryable=False)
    return LLMError(f"{label}: เชื่อมต่อไม่ได้ ({type(e).__name__}: {e})", retryable=True)


class HttpLLMClient(BaseLLMClient):
    """ฐานของ client ที่คุยผ่าน HTTP — subclass ระบุ header/endpoint/รูปแบบ payload ของตัวเอง"""

    api_format = ""

    def __init__(
        self,
        provider_id: str,
        base_url: str,
        model_name: Optional[str] = None,
        key_manager: Optional[KeyManager] = None,
        headers: Optional[Dict[str, str]] = None,
        timeout: float = 300.0,
        default_temperature: float = 0.3,
        default_max_tokens: Optional[int] = 4096,
    ):
        self.provider_id = provider_id
        self.base_url = (base_url or "").rstrip("/")
        self.model_name = model_name
        self.keys = key_manager
        self.extra_headers = dict(headers or {})
        self.timeout = timeout
        self.default_temperature = default_temperature
        self.default_max_tokens = default_max_tokens

    # ── hooks สำหรับ subclass ──
    def auth_headers(self, key: Optional[str]) -> Dict[str, str]:
        return {"Authorization": f"Bearer {key}"} if key else {}

    def url(self, path: str) -> str:
        return f"{self.base_url}{path}"

    def models_path(self) -> str:
        return "/models"

    # ── HTTP ──
    @property
    def _label(self) -> str:
        return f"[{self.provider_id}]"

    def _timeout(self) -> httpx.Timeout:
        return httpx.Timeout(connect=15.0, read=self.timeout, write=60.0, pool=15.0)

    def _scrub(self, text: str) -> str:
        """กันคีย์หลุดไปในข้อความ error"""
        for k in (self.keys.keys if self.keys else []):
            if k and len(k) >= 6:
                text = text.replace(k, "***")
        return text

    def _status_error(self, status: int, body: str) -> LLMError:
        detail = self._scrub(extract_error_detail(body))
        retryable = status in RETRYABLE_STATUS
        if status in (401, 403):
            msg = f"{self._label} ถูกปฏิเสธ ({status}): ตรวจสอบ API key ของ provider นี้ — {detail}"
        elif status == 404:
            msg = f"{self._label} ไม่พบ endpoint หรือโมเดล (404): {detail}"
        elif status == 429:
            msg = f"{self._label} ถูกจำกัดอัตราการเรียก (429): {detail}"
        elif status >= 500:
            msg = f"{self._label} เซิร์ฟเวอร์ผิดพลาดหรือโอเวอร์โหลด ({status}): {detail}"
        else:
            msg = f"{self._label} ตอบกลับผิดพลาด ({status}): {detail}"
        return LLMError(msg.strip(), retryable=retryable)

    @contextmanager
    def _send(self, method: str, path: str, payload: Optional[dict] = None, stream: bool = False):
        """ส่ง request 1 ครั้ง (ลองคีย์ถัดไปเมื่อ 401/403/429 ถ้ามีหลายคีย์) แล้ว yield httpx.Response"""
        attempts = max(1, self.keys.count if self.keys else 1)
        for attempt in range(attempts):
            key = self.keys.get_key() if self.keys else None
            headers = {"Content-Type": "application/json", **self.auth_headers(key), **self.extra_headers}
            if stream:
                headers["Accept"] = "text/event-stream"
            client = httpx.Client(timeout=self._timeout())
            try:
                req = client.build_request(method, self.url(path), json=payload, headers=headers)
                resp = client.send(req, stream=True)
            except httpx.HTTPError as e:
                client.close()
                raise connection_error(e, self._label) from e
            if resp.status_code >= 400:
                try:
                    body = resp.read().decode("utf-8", errors="ignore")
                except httpx.HTTPError:
                    body = ""
                resp.close()
                client.close()
                if resp.status_code in KEY_ROTATE_STATUS and attempt + 1 < attempts:
                    continue
                raise self._status_error(resp.status_code, body)
            try:
                yield resp
            finally:
                resp.close()
                client.close()
            return

    def _request_json(self, method: str, path: str, payload: Optional[dict] = None) -> Any:
        with self._send(method, path, payload) as resp:
            try:
                body = resp.read().decode("utf-8", errors="ignore")
            except httpx.HTTPError as e:
                raise connection_error(e, self._label) from e
        try:
            return json.loads(body)
        except Exception:
            raise LLMError(f"{self._label} ตอบกลับไม่ใช่ JSON: {self._scrub(body[:200])}", retryable=True)

    def _stream_events(self, path: str, payload: dict) -> Iterator[Tuple[str, dict]]:
        """POST แบบ stream แล้ว yield (event, json) ของแต่ละ SSE (ข้าม [DONE] และ JSON ที่เสีย)"""
        with self._send("POST", path, payload, stream=True) as resp:
            for event, data in iter_sse(resp):
                if data.strip() == "[DONE]":
                    return
                try:
                    yield event, json.loads(data)
                except Exception:
                    continue

    def _raise_stream_error(self, err: Any):
        """error ที่ provider ส่งมาใน body ของสตรีม — แยกชั่วคราว/ถาวรจากชนิดของ error"""
        if isinstance(err, dict):
            typ = str(err.get("type") or err.get("code") or err.get("status") or "")
            msg = str(err.get("message") or err)
        else:
            typ, msg = "", str(err)
        text = self._scrub(f"{typ}: {msg}" if typ else msg)[:300]
        raise LLMError(f"{self._label} {text}", retryable=is_transient_error_text(text))

    # ── models ──
    def fetch_models(self) -> List[str]:
        """ถาม /models ของ provider (โยน LLMError เมื่อล้มเหลว)"""
        return parse_model_ids(self._request_json("GET", self.models_path()))

    def list_models(self) -> List[str]:
        try:
            return sorted(self.fetch_models())
        except Exception:
            return []

    # ── ส่วนที่ subclass ต้องทำ ──
    def _generate_payload(self, messages: List[Message], config: Optional[GenerationConfig]) -> Tuple[str, dict]:
        raise NotImplementedError

    def _parse_generate(self, data: dict) -> Tuple[str, Optional[Dict[str, int]], Optional[str]]:
        raise NotImplementedError

    def _need_model(self) -> str:
        if not self.model_name:
            raise LLMError(f"{self._label} ยังไม่ได้เลือกโมเดล (ตั้งโมเดลใน Providers หรือหน้าตั้งค่า)", retryable=False)
        return self.model_name

    # ── public API (non-tool) ──
    def generate(self, messages: List[Message], config: Optional[GenerationConfig] = None) -> LLMResponse:
        path, payload = self._generate_payload(messages, config)
        start = time.perf_counter()
        data = self._request_json("POST", path, payload)
        if isinstance(data, dict) and data.get("error"):
            self._raise_stream_error(data["error"])
        text, usage, finish = self._parse_generate(data)
        return LLMResponse(
            text=strip_think(text) if "<think>" in text else text,
            model_name=self.model_name or "",
            provider=self.provider_id,
            latency_ms=(time.perf_counter() - start) * 1000,
            usage=usage or {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            finish_reason=finish,
            raw_response=data,
        )

    def generate_stream(self, messages: List[Message], config: Optional[GenerationConfig] = None):
        """stream ข้อความล้วน (ไม่มี tool) — raise LLMError เมื่อล้มเหลว ไม่ส่ง error ปนเป็นข้อความ"""
        for chunk in self.chat_stream(messages, [], config):
            if chunk.kind == "text" and chunk.text:
                yield LLMStreamChunk(text=chunk.text)
            elif chunk.kind == "finish":
                yield LLMStreamChunk(text="", is_last=True, usage=chunk.usage)

    def _cfg_temperature(self, config: Optional[GenerationConfig]) -> float:
        return config.temperature if config else self.default_temperature

    def _cfg_max_tokens(self, config: Optional[GenerationConfig]) -> Optional[int]:
        return config.max_tokens if config else self.default_max_tokens


def tool_input_schema(t: ToolSpec) -> Dict[str, Any]:
    """schema ของ tool ที่ปลอดภัยสำหรับทุกเจ้า (ต้องเป็น object เสมอ)"""
    schema = t.parameters or {"type": "object", "properties": {}}
    if "type" not in schema:
        schema = {"type": "object", **schema}
    return schema


_SAFE_NAME = re.compile(r"[^a-zA-Z0-9_-]")


def safe_tool_name(name: str) -> str:
    return _SAFE_NAME.sub("_", name or "")
