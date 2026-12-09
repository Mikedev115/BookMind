"""
OpenAI Responses client  (POST {base_url}/responses)

รองรับ native function calling + streaming: ประกอบ arguments จาก
response.function_call_arguments.delta ตาม output_index
"""
import json
from typing import Any, Dict, Generator, List, Optional, Tuple

from bookmind.providers.shared import cache as prompt_cache
from bookmind.providers.shared.http_client import HttpLLMClient, tool_input_schema
from bookmind.providers.shared.tool_stream import (
    LLMError,
    StepChunk,
    new_call_id,
    parse_arguments,
)
from bookmind.providers.shared.types import GenerationConfig, Message, ToolCall, ToolSpec


def to_responses_input(messages: List[Message]) -> Tuple[str, List[Dict[str, Any]]]:
    """-> (instructions, input items)"""
    system_parts: List[str] = []
    items: List[Dict[str, Any]] = []
    for m in messages:
        if m.role == "system":
            if m.content:
                system_parts.append(m.content)
        elif m.role == "assistant":
            if m.content:
                items.append({"role": "assistant", "content": m.content})
            for tc in m.tool_calls:
                items.append({
                    "type": "function_call",
                    "call_id": tc.id,
                    "name": tc.name,
                    "arguments": tc.raw_arguments
                    if (tc.raw_arguments and not tc.arguments)
                    else json.dumps(tc.arguments, ensure_ascii=False),
                })
        elif m.role == "tool":
            items.append({"type": "function_call_output", "call_id": m.tool_call_id or "", "output": m.content})
        else:
            items.append({"role": "user", "content": m.content})
    return "\n\n".join(system_parts), items


class OpenAIResponsesClient(HttpLLMClient):
    api_format = "openai-responses"

    def _body(self, messages, config, stream: bool, tools: Optional[List[ToolSpec]] = None) -> dict:
        instructions, items = to_responses_input(messages)
        body: Dict[str, Any] = {
            "model": self._need_model(),
            "input": items,
            "stream": stream,
            "store": False,
        }
        if instructions:
            body["instructions"] = instructions
        if self._cfg_temperature(config) is not None:
            body["temperature"] = self._cfg_temperature(config)
        mt = self._cfg_max_tokens(config)
        if mt:
            body["max_output_tokens"] = mt
        if config and config.top_p is not None:
            body["top_p"] = config.top_p
        if tools:
            body["tools"] = [
                {"type": "function", "name": t.name, "description": t.description, "parameters": tool_input_schema(t)}
                for t in tools
            ]
        key = prompt_cache.cache_key_of(config)
        if key and prompt_cache.is_openai_host(self.base_url):
            body["prompt_cache_key"] = key
        return body

    # ── non-stream ──
    def _generate_payload(self, messages, config):
        return "/responses", self._body(messages, config, stream=False)

    def _parse_generate(self, data):
        text = ""
        for item in data.get("output") or []:
            if item.get("type") == "message":
                for part in item.get("content") or []:
                    if part.get("type") in ("output_text", "text"):
                        text += part.get("text", "")
        if not text and isinstance(data.get("output_text"), str):
            text = data["output_text"]
        usage = prompt_cache.openai_usage(data.get("usage"))
        finish = "length" if (data.get("incomplete_details") or {}).get("reason") == "max_output_tokens" else "stop"
        return text, usage, finish

    # ── stream + tools ──
    def chat_stream(
        self,
        messages: List[Message],
        tools: Optional[List[ToolSpec]] = None,
        config: Optional[GenerationConfig] = None,
    ) -> Generator[StepChunk, None, None]:
        tools = tools or []
        payload = self._body(messages, config, stream=True, tools=tools)
        calls: Dict[Any, Dict[str, str]] = {}  # output_index -> {id,name,args}
        order: List[Any] = []
        finish = None
        usage = None

        def slot(idx):
            if idx not in calls:
                calls[idx] = {"id": "", "name": "", "args": "", "done": ""}
                order.append(idx)
            return calls[idx]

        for event, obj in self._stream_events("/responses", payload):
            if not isinstance(obj, dict):
                continue
            etype = obj.get("type") or event
            if etype == "response.output_text.delta":
                if obj.get("delta"):
                    yield StepChunk(kind="text", text=obj["delta"])
            elif etype in ("response.reasoning_summary_text.delta", "response.reasoning_text.delta"):
                if obj.get("delta"):
                    yield StepChunk(kind="reasoning", text=obj["delta"])
            elif etype in ("response.output_item.added", "response.output_item.done"):
                item = obj.get("item") or {}
                if item.get("type") == "function_call":
                    s = slot(obj.get("output_index", len(order)))
                    s["id"] = item.get("call_id") or item.get("id") or s["id"]
                    s["name"] = item.get("name") or s["name"]
                    if etype.endswith("done") and item.get("arguments"):
                        s["done"] = item["arguments"]
            elif etype == "response.function_call_arguments.delta":
                slot(obj.get("output_index", len(order)))["args"] += obj.get("delta", "")
            elif etype == "response.function_call_arguments.done":
                if obj.get("arguments"):
                    slot(obj.get("output_index", len(order)))["done"] = obj["arguments"]
            elif etype in ("response.completed", "response.incomplete"):
                resp = obj.get("response") or {}
                u = resp.get("usage") or {}
                if u:
                    usage = prompt_cache.openai_usage(u)
                if (resp.get("incomplete_details") or {}).get("reason") == "max_output_tokens":
                    finish = "length"
            elif etype in ("response.failed",):
                err = (obj.get("response") or {}).get("error") or {"message": "response.failed"}
                self._raise_stream_error(err)
            elif etype == "error":
                self._raise_stream_error(obj.get("error") or obj)

        emitted = 0
        for idx in order:
            s = calls[idx]
            raw_args = s["done"] or s["args"]
            if not (s["name"] or raw_args):
                continue
            args, raw = parse_arguments(raw_args)
            emitted += 1
            yield StepChunk(
                kind="tool_call",
                tool_call=ToolCall(id=s["id"] or new_call_id(), name=s["name"], arguments=args, raw_arguments=raw),
            )
        if emitted:
            finish = "tool_calls"
        yield StepChunk(kind="finish", finish_reason=finish or "stop", usage=usage)
