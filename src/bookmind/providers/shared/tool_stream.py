"""
Tool-calling primitives ที่ใช้ร่วมกันทุก provider

- StepChunk      : ชิ้นข้อมูลที่ stream ออกมาจากโมเดลใน 1 step (text / reasoning / tool_call / finish)
- LLMError       : error จากการเรียกโมเดล พร้อมบอกว่า retry ได้ไหม
- TextStreamParser : แยก <think>…</think> และ <tool_call>…</tool_call> ออกจากข้อความที่ stream มา
- prompted_*     : โปรโตคอลสำรอง (Hermes/Qwen) สำหรับ provider ที่ไม่มี native tool calling
"""
import json
import re
import uuid
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional

from bookmind.providers.shared.types import Message, ToolCall, ToolSpec


class LLMError(RuntimeError):
    """error จากโมเดล/เครือข่าย — retryable=True แปลว่าลองใหม่ได้ (timeout, 429, 5xx)"""

    def __init__(self, message: str, retryable: bool = False):
        super().__init__(message)
        self.retryable = retryable


@dataclass
class StepChunk:
    """kind: text | reasoning | tool_call | finish"""
    kind: str
    text: str = ""
    tool_call: Optional[ToolCall] = None
    finish_reason: Optional[str] = None  # stop | tool_calls | length
    usage: Optional[Dict[str, int]] = None


def new_call_id() -> str:
    return "call_" + uuid.uuid4().hex[:12]


def parse_arguments(raw: Any) -> "tuple[Dict[str, Any], Optional[str]]":
    """แปลง arguments ที่โมเดลส่งมา (str หรือ dict) เป็น dict — คืน (args, raw_ถ้า_parse_ไม่ได้)"""
    if isinstance(raw, dict):
        return raw, None
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return {}, None
    if isinstance(raw, str):
        try:
            val = json.loads(raw)
            if isinstance(val, dict):
                return val, None
        except Exception:
            pass
        return {}, raw
    return {}, str(raw)


# ──────────────────────────────────────────────
# Streaming parser: <think> / <tool_call>
# ──────────────────────────────────────────────
_TAGS = ("<think>", "</think>", "<tool_call>", "</tool_call>")
_MAX_TAG = max(len(t) for t in _TAGS)


class TextStreamParser:
    """
    รับข้อความที่ stream มาเป็นชิ้น ๆ แล้วแยกเป็น (kind, text)
      kind = "text"      เนื้อหาที่แสดงให้ผู้ใช้
      kind = "reasoning" เนื้อหาใน <think>…</think>
    และเก็บ <tool_call>{json}</tool_call> ไว้ใน .tool_calls (ไม่ปล่อยออกเป็น text)
    ถ้า parse_tool_calls=False จะไม่แตะ <tool_call> (ปล่อยเป็น text ปกติ)
    """

    def __init__(self, parse_tool_calls: bool = True):
        self.parse_tool_calls = parse_tool_calls
        self._buf = ""
        self._mode = "text"  # text | think | call
        self._call_buf = ""
        self.tool_calls: List[ToolCall] = []

    def feed(self, chunk: str) -> Iterator["tuple[str, str]"]:
        self._buf += chunk
        yield from self._drain(final=False)

    def finish(self) -> Iterator["tuple[str, str]"]:
        yield from self._drain(final=True)
        if self._mode == "call" and self._call_buf.strip():
            self._add_call(self._call_buf)  # tag ปิดหาย — ลอง parse เท่าที่มี
        self._call_buf = ""

    # ── internals ──
    def _drain(self, final: bool) -> Iterator["tuple[str, str]"]:
        while self._buf:
            if self._mode == "call":
                end = self._buf.find("</tool_call>")
                if end == -1:
                    self._call_buf += self._buf
                    self._buf = ""
                    return
                self._call_buf += self._buf[:end]
                self._buf = self._buf[end + len("</tool_call>"):]
                self._add_call(self._call_buf)
                self._call_buf = ""
                self._mode = "text"
                continue

            kind = "reasoning" if self._mode == "think" else "text"
            idx = self._buf.find("<")
            if idx == -1:
                yield kind, self._buf
                self._buf = ""
                return
            if idx > 0:
                yield kind, self._buf[:idx]
                self._buf = self._buf[idx:]
            # buf ขึ้นต้นด้วย "<"
            matched = next((t for t in _TAGS if self._buf.startswith(t)), None)
            if matched:
                self._buf = self._buf[len(matched):]
                if matched == "<think>":
                    self._mode = "think"
                elif matched == "</think>":
                    self._mode = "text"
                elif matched == "<tool_call>" and self.parse_tool_calls:
                    self._mode = "call"
                elif matched == "</tool_call>" and self.parse_tool_calls:
                    pass
                else:
                    yield kind, matched
                continue
            # อาจเป็น tag ที่มาไม่ครบ → รอชิ้นถัดไป (เว้นแต่จบสตรีมแล้ว)
            if not final and len(self._buf) < _MAX_TAG and any(t.startswith(self._buf) for t in _TAGS):
                return
            yield kind, "<"
            self._buf = self._buf[1:]

    def _add_call(self, body: str):
        body = body.strip()
        if not body:
            return
        try:
            obj = json.loads(body)
        except Exception:
            # โมเดลเล็กมักส่ง JSON ผิด — เก็บไว้ให้ loop ส่ง error กลับไปให้แก้
            self.tool_calls.append(
                ToolCall(id=new_call_id(), name="", arguments={}, raw_arguments=body)
            )
            return
        name = obj.get("name", "") if isinstance(obj, dict) else ""
        args, raw = parse_arguments(obj.get("arguments", obj.get("parameters")) if isinstance(obj, dict) else None)
        self.tool_calls.append(ToolCall(id=new_call_id(), name=name, arguments=args, raw_arguments=raw))


def strip_think(text: str) -> str:
    """ตัด <think>…</think> ออกจากข้อความที่ได้มาแบบไม่ stream"""
    return re.sub(r"<think>.*?</think>\s*", "", text, flags=re.DOTALL).strip()


# ──────────────────────────────────────────────
# Prompted tool protocol (Hermes / Qwen format)
# ──────────────────────────────────────────────
_TOOL_PROMPT = """

# Tools

You may call one or more functions to assist with the user query.
You are provided with function signatures within <tools></tools> XML tags:
<tools>
{tools}
</tools>

For each function call, return a JSON object within <tool_call></tool_call> XML tags:
<tool_call>
{{"name": <function-name>, "arguments": <args-json-object>}}
</tool_call>

When you have all the information you need, answer normally WITHOUT any <tool_call> tag."""


def prompted_messages(messages: List[Message], tools: List[ToolSpec]) -> List[Dict[str, str]]:
    """แปลง transcript (มี tool role) เป็นข้อความธรรมดา + ฝัง tool schema ลง system prompt"""
    out: List[Dict[str, str]] = []
    tools_block = "\n".join(
        json.dumps({"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.parameters}}, ensure_ascii=False)
        for t in tools
    )
    for m in messages:
        if m.role == "system":
            content = m.content + (_TOOL_PROMPT.format(tools=tools_block) if tools else "")
            out.append({"role": "system", "content": content})
        elif m.role == "assistant":
            content = m.content or ""
            for tc in m.tool_calls:
                call = json.dumps({"name": tc.name, "arguments": tc.arguments}, ensure_ascii=False)
                content += f"\n<tool_call>\n{call}\n</tool_call>"
            out.append({"role": "assistant", "content": content.strip()})
        elif m.role == "tool":
            block = f"<tool_response>\n{m.content}\n</tool_response>"
            if out and out[-1]["role"] == "user" and out[-1]["content"].startswith("<tool_response>"):
                out[-1]["content"] += "\n" + block  # รวมผลหลาย tool เป็น user turn เดียว
            else:
                out.append({"role": "user", "content": block})
        else:
            out.append({"role": m.role, "content": m.content})
    if tools and not any(o["role"] == "system" for o in out):
        out.insert(0, {"role": "system", "content": _TOOL_PROMPT.format(tools=tools_block).strip()})
    return out
