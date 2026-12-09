"""
Generic OpenAI Chat Completions client  (POST {base_url}/chat/completions)

ใช้กับ OpenAI, Gemini (openai-compat), Groq, OpenRouter, Ollama (/v1), vLLM, LM Studio, proxy ฯลฯ
รองรับ native tool calling + streaming (ประกอบ arguments ที่มาเป็นชิ้น ๆ), reasoning delta, <think> ในเนื้อหา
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


def to_openai_messages(messages: List[Message]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for m in messages:
        if m.role == "assistant" and m.tool_calls:
            out.append({
                "role": "assistant",
                "content": m.content or None,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": tc.raw_arguments
                            if (tc.raw_arguments and not tc.arguments)
                            else json.dumps(tc.arguments, ensure_ascii=False),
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


def to_openai_tools(tools: List[ToolSpec]) -> List[Dict[str, Any]]:
    return [
        {"type": "function", "function": {"name": t.name, "description": t.description, "parameters": tool_input_schema(t)}}
        for t in tools
    ]


class OpenAIChatClient(HttpLLMClient):
    api_format = "openai-chat"

    def _body(self, messages, config, stream: bool, tools: Optional[List[ToolSpec]] = None) -> dict:
        model = self._need_model()
        body: Dict[str, Any] = {
            "model": model,
            "messages": to_openai_messages(messages),
            "temperature": self._cfg_temperature(config),
            "stream": stream,
        }
        if stream:
            body["stream_options"] = {"include_usage": True}   # ไม่งั้นหลายเจ้าไม่ส่ง usage (และตัวเลข cache) มาตอน stream
        max_tokens = self._cfg_max_tokens(config)
        if max_tokens:
            body["max_tokens"] = max_tokens
        if config:
            if config.top_p is not None:
                body["top_p"] = config.top_p
            if config.stop_sequences:
                body["stop"] = config.stop_sequences
        if tools:
            body["tools"] = to_openai_tools(tools)
        self._apply_cache(body, model, config)
        self._customize_body(body)
        return body

    def _apply_cache(self, body: dict, model: str, config) -> None:
        """แคช prefix ตามที่แต่ละเจ้ารองรับ (ดู core/llm/shared/cache.py) — เจ้าอื่นแคชอัตโนมัติ ไม่ต้องใส่อะไร"""
        key = prompt_cache.cache_key_of(config)
        if prompt_cache.is_openai_host(self.base_url) and key:
            body["prompt_cache_key"] = key
        if prompt_cache.is_openrouter(self.base_url) and key:
            body["session_id"] = key                          # ตรึง upstream ตั้งแต่ request แรก
        if prompt_cache.openrouter_explicit_cache(self.base_url, model):
            self._mark_claude_breakpoints(body)

    @staticmethod
    def _mark_claude_breakpoints(body: dict) -> None:
        """Claude ผ่าน OpenRouter ต้องมี cache_control: tools ตัวสุดท้าย, system, ข้อความล่าสุด (3 จาก 4 จุดที่ API อนุญาต)"""
        tools = body.get("tools")
        if tools:
            tools[-1]["cache_control"] = dict(prompt_cache.EPHEMERAL)

        def mark(msg: dict) -> None:
            content = msg.get("content")
            if isinstance(content, str) and content:
                msg["content"] = [{"type": "text", "text": content, "cache_control": dict(prompt_cache.EPHEMERAL)}]

        msgs = body["messages"]
        for m in msgs:                                            # system เดียวพอ (ตัวแรกที่เจอ)
            if m["role"] == "system":
                mark(m)
                break
        for m in reversed(msgs):                                  # ประวัติที่โตขึ้นทีละ turn: ตัวล่าสุดที่ไม่ใช่ system
            if m["role"] != "system" and isinstance(m.get("content"), str) and m["content"]:
                mark(m)
                break

    def _customize_body(self, body: dict) -> None:
        """จุดให้ subclass เติม field เฉพาะเจ้า (เช่น chat_template_kwargs)"""

    # ── non-stream ──
    def _generate_payload(self, messages, config) -> Tuple[str, dict]:
        return "/chat/completions", self._body(messages, config, stream=False)

    def _parse_generate(self, data):
        try:
            choice = data["choices"][0]
            text = (choice.get("message") or {}).get("content") or ""
        except Exception:
            raise LLMError(f"{self._label} รูปแบบคำตอบไม่ถูกต้อง: {str(data)[:200]}", retryable=True)
        usage = prompt_cache.openai_usage(data.get("usage"))
        return text, usage, choice.get("finish_reason")

    # ── stream + native tools ──
    def chat_stream(
        self,
        messages: List[Message],
        tools: Optional[List[ToolSpec]] = None,
        config: Optional[GenerationConfig] = None,
    ) -> Generator[StepChunk, None, None]:
        tools = tools or []
        payload = self._body(messages, config, stream=True, tools=tools)
        parser = TextStreamParser(parse_tool_calls=False)  # native: tool call มาทาง delta.tool_calls
        slots: List[Dict[str, str]] = []  # ตามลำดับที่เจอ
        by_index: Dict[Any, Dict[str, str]] = {}
        finish = None
        usage = None
        got_any = False

        for _event, obj in self._stream_events("/chat/completions", payload):
            if not isinstance(obj, dict):
                continue
            if obj.get("error"):
                self._raise_stream_error(obj["error"])
            if obj.get("usage"):
                usage = prompt_cache.openai_usage(obj["usage"])
            for choice in obj.get("choices") or []:
                delta = choice.get("delta") or {}
                reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                if isinstance(reasoning, str) and reasoning:
                    got_any = True
                    yield StepChunk(kind="reasoning", text=reasoning)
                if delta.get("content"):
                    got_any = True
                    for kind, text in parser.feed(delta["content"]):
                        yield StepChunk(kind=kind, text=text)
                for tc in delta.get("tool_calls") or []:
                    got_any = True
                    slot = self._slot_for(tc, slots, by_index)
                    if tc.get("id"):
                        slot["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        slot["name"] += fn["name"]
                    if fn.get("arguments"):
                        slot["args"] += fn["arguments"] if isinstance(fn["arguments"], str) else json.dumps(fn["arguments"])
                if choice.get("finish_reason"):
                    finish = choice["finish_reason"]

        for kind, text in parser.finish():
            yield StepChunk(kind=kind, text=text)
        calls = [s for s in slots if s["name"] or s["args"]]
        for slot in calls:
            args, raw = parse_arguments(slot["args"])
            yield StepChunk(
                kind="tool_call",
                tool_call=ToolCall(id=slot["id"] or new_call_id(), name=slot["name"], arguments=args, raw_arguments=raw),
            )
        if calls:
            finish = "tool_calls"
        elif finish == "length":
            pass
        else:
            finish = "stop"
        yield StepChunk(kind="finish", finish_reason=finish, usage=usage)

    @staticmethod
    def _slot_for(tc: dict, slots: List[Dict[str, str]], by_index: Dict[Any, Dict[str, str]]) -> Dict[str, str]:
        """หา slot ของ tool call — บางเจ้า (Gemini compat) ไม่ส่ง index มา"""
        idx = tc.get("index")
        if idx is None:
            if tc.get("id"):
                for s in slots:
                    if s["id"] == tc["id"]:
                        return s
                idx = f"id:{tc['id']}"
            elif slots:
                return slots[-1]
            else:
                idx = 0
        if idx not in by_index:
            slot = {"id": "", "name": "", "args": ""}
            by_index[idx] = slot
            slots.append(slot)
        return by_index[idx]
