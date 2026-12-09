"""
Anthropic Messages client  (POST {base}/v1/messages)

base_url เป็นรากของ API (เช่น https://api.anthropic.com) — ถ้าผู้ใช้ใส่ท้ายด้วย /v1 ก็ใช้ได้
รองรับ native tool use + streaming: ประกอบ input_json_delta ตาม content block index
"""
import json
from typing import Any, Dict, Generator, List, Optional, Tuple

from bookmind.providers.shared import cache as prompt_cache
from bookmind.providers.shared.http_client import HttpLLMClient, tool_input_schema
from bookmind.providers.shared.tool_stream import (
    LLMError,
    StepChunk,
    TextStreamParser,
    new_call_id,
    parse_arguments,
)
from bookmind.providers.shared.types import GenerationConfig, Message, ToolCall, ToolSpec

# ค่า "ต่ำสุดที่ใช้ได้" ของ header เวอร์ชัน — override ได้ด้วย env ANTHROPIC_API_VERSION
# (เป็น contract ของ header ไม่ใช่รายการที่ provider เปลี่ยนเอง จึงเป็นค่าเริ่มต้นแบบ offline floor)
DEFAULT_API_VERSION = "2023-06-01"

_STOP_MAP = {"end_turn": "stop", "stop_sequence": "stop", "tool_use": "tool_calls", "max_tokens": "length"}


def to_anthropic_messages(messages: List[Message]) -> Tuple[str, List[Dict[str, Any]]]:
    """-> (system, messages) — ผล tool หลายอันที่ติดกันรวมเป็น user turn เดียว"""
    system_parts: List[str] = []
    out: List[Dict[str, Any]] = []

    def push(role: str, blocks: List[Dict[str, Any]]):
        if out and out[-1]["role"] == role:
            out[-1]["content"].extend(blocks)
        else:
            out.append({"role": role, "content": list(blocks)})

    for m in messages:
        if m.role == "system":
            if m.content:
                system_parts.append(m.content)
        elif m.role == "assistant":
            blocks: List[Dict[str, Any]] = []
            if m.content:
                blocks.append({"type": "text", "text": m.content})
            for tc in m.tool_calls:
                blocks.append({"type": "tool_use", "id": tc.id, "name": tc.name, "input": tc.arguments or {}})
            if blocks:
                push("assistant", blocks)
        elif m.role == "tool":
            push("user", [{"type": "tool_result", "tool_use_id": m.tool_call_id or "", "content": m.content}])
        else:
            push("user", [{"type": "text", "text": m.content}])
    return "\n\n".join(system_parts), out


class AnthropicMessagesClient(HttpLLMClient):
    api_format = "anthropic-messages"

    def __init__(self, *args, api_version: Optional[str] = None, **kwargs):
        super().__init__(*args, **kwargs)
        import os
        self.api_version = api_version or os.getenv("ANTHROPIC_API_VERSION") or DEFAULT_API_VERSION

    def auth_headers(self, key):
        h = {"anthropic-version": self.api_version}
        if key:
            h["x-api-key"] = key
        return h

    def url(self, path: str) -> str:
        base = self.base_url[:-3] if self.base_url.endswith("/v1") else self.base_url
        return f"{base}{path}"

    def models_path(self) -> str:
        return "/v1/models?limit=1000"

    def _body(self, messages, config, stream: bool, tools: Optional[List[ToolSpec]] = None) -> dict:
        system, msgs = to_anthropic_messages(messages)
        body: Dict[str, Any] = {
            "model": self._need_model(),
            "messages": msgs,
            "max_tokens": self._cfg_max_tokens(config) or 4096,  # Anthropic บังคับต้องมี
            "temperature": self._cfg_temperature(config),
            "stream": stream,
        }
        cached = prompt_cache.anthropic_explicit_cache(self.base_url)
        if system:
            # รูปแบบ block ต่อเมื่อต้องติด cache_control — เจ้าที่ไม่แคชด้วย marker ได้ string เหมือนเดิม
            body["system"] = (
                [{"type": "text", "text": system, "cache_control": dict(prompt_cache.EPHEMERAL)}] if cached else system
            )
        if config:
            if config.top_p is not None:
                body["top_p"] = config.top_p
            if config.top_k is not None:
                body["top_k"] = config.top_k
            if config.stop_sequences:
                body["stop_sequences"] = config.stop_sequences
        if tools:
            body["tools"] = [
                {"name": t.name, "description": t.description, "input_schema": tool_input_schema(t)} for t in tools
            ]
        if cached:
            if body.get("tools"):
                body["tools"][-1]["cache_control"] = dict(prompt_cache.EPHEMERAL)     # คลุมทุก definition ก่อนหน้า
            if msgs and msgs[-1]["content"]:
                msgs[-1]["content"][-1]["cache_control"] = dict(prompt_cache.EPHEMERAL)  # ประวัติที่โตขึ้นทีละ turn
        return body

    # ── non-stream ──
    def _generate_payload(self, messages, config):
        return "/v1/messages", self._body(messages, config, stream=False)

    def _parse_generate(self, data):
        text = "".join(b.get("text", "") for b in data.get("content") or [] if b.get("type") == "text")
        usage = prompt_cache.anthropic_usage(data.get("usage"))
        return text, usage, _STOP_MAP.get(data.get("stop_reason"), data.get("stop_reason"))

    # ── stream + tools ──
    def chat_stream(
        self,
        messages: List[Message],
        tools: Optional[List[ToolSpec]] = None,
        config: Optional[GenerationConfig] = None,
    ) -> Generator[StepChunk, None, None]:
        tools = tools or []
        payload = self._body(messages, config, stream=True, tools=tools)
        parser = TextStreamParser(parse_tool_calls=False)
        blocks: Dict[int, Dict[str, str]] = {}  # index -> tool_use accumulator
        order: List[int] = []
        finish = None
        start_usage: Dict[str, Any] = {}
        out_tokens = 0

        for event, obj in self._stream_events("/v1/messages", payload):
            if not isinstance(obj, dict):
                continue
            etype = obj.get("type") or event
            if etype == "message_start":
                start_usage = (obj.get("message") or {}).get("usage") or {}
            elif etype == "content_block_start":
                block = obj.get("content_block") or {}
                if block.get("type") == "tool_use":
                    idx = obj.get("index", len(order))
                    blocks[idx] = {"id": block.get("id", ""), "name": block.get("name", ""), "args": ""}
                    order.append(idx)
            elif etype == "content_block_delta":
                d = obj.get("delta") or {}
                dt = d.get("type")
                if dt == "text_delta" and d.get("text"):
                    for kind, text in parser.feed(d["text"]):
                        yield StepChunk(kind=kind, text=text)
                elif dt == "thinking_delta" and d.get("thinking"):
                    yield StepChunk(kind="reasoning", text=d["thinking"])
                elif dt == "input_json_delta":
                    b = blocks.get(obj.get("index"))
                    if b is not None:
                        b["args"] += d.get("partial_json", "")
            elif etype == "message_delta":
                d = obj.get("delta") or {}
                if d.get("stop_reason"):
                    finish = _STOP_MAP.get(d["stop_reason"], d["stop_reason"])
                out_tokens = (obj.get("usage") or {}).get("output_tokens", out_tokens)
            elif etype == "error":
                self._raise_stream_error(obj.get("error") or obj)

        for kind, text in parser.finish():
            yield StepChunk(kind=kind, text=text)
        emitted = 0
        for idx in order:
            b = blocks[idx]
            args, raw = parse_arguments(b["args"])
            emitted += 1
            yield StepChunk(
                kind="tool_call",
                tool_call=ToolCall(id=b["id"] or new_call_id(), name=b["name"], arguments=args, raw_arguments=raw),
            )
        if emitted:
            finish = "tool_calls"
        usage = prompt_cache.anthropic_usage({**start_usage, "output_tokens": out_tokens})
        yield StepChunk(kind="finish", finish_reason=finish or "stop", usage=usage)
