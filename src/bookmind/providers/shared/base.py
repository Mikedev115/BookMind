from abc import ABC, abstractmethod
from typing import List, Generator, Optional

from bookmind.providers.shared.types import Message, GenerationConfig, ToolSpec
from bookmind.providers.shared.response import LLMResponse, LLMStreamChunk
from bookmind.providers.shared.tool_stream import (
    LLMError,
    StepChunk,
    TextStreamParser,
    prompted_messages,
)


class BaseLLMClient(ABC):
    @abstractmethod
    def generate(
        self,
        messages: List[Message],
        config: Optional[GenerationConfig] = None
    ) -> LLMResponse:
        pass

    @abstractmethod
    def generate_stream(
        self,
        messages: List[Message],
        config: Optional[GenerationConfig] = None
    ) -> Generator[LLMStreamChunk, None, None]:
        pass

    @abstractmethod
    def list_models(self) -> List[str]:
        """List available models for this provider."""
        pass

    def fetch_models(self) -> List[str]:
        """เหมือน list_models แต่โยน LLMError เมื่อถามไม่ได้ (ใช้ตอนทดสอบการเชื่อมต่อ/รีเฟรชรายการ)"""
        return self.list_models()

    # ──────────────────────────────────────────────
    # Tool calling (1 step ของ agent loop)
    # ──────────────────────────────────────────────
    def chat_stream(
        self,
        messages: List[Message],
        tools: Optional[List[ToolSpec]] = None,
        config: Optional[GenerationConfig] = None,
    ) -> Generator[StepChunk, None, None]:
        """
        เรียกโมเดล 1 ครั้งแบบ stream พร้อม tool — yield StepChunk (text/reasoning/tool_call/finish)
        และ raise LLMError เมื่อล้มเหลว

        ค่าเริ่มต้นใช้โปรโตคอลสำรอง (Hermes <tool_call>) ผ่าน generate_stream ที่ทุก provider มี
        provider ที่มี native tool calling (เช่น llama.cpp) ให้ override เมธอดนี้
        """
        tools = tools or []
        payload = prompted_messages(messages, tools)
        prompted = [Message(role=m["role"], content=m["content"]) for m in payload]
        parser = TextStreamParser(parse_tool_calls=bool(tools))

        for chunk in self.generate_stream(prompted, config):
            if _is_error_text(chunk.text):
                raise LLMError(chunk.text.strip(), retryable=_looks_transient(chunk.text))
            for kind, text in parser.feed(chunk.text):
                yield StepChunk(kind=kind, text=text)
        for kind, text in parser.finish():
            yield StepChunk(kind=kind, text=text)

        for call in parser.tool_calls:
            yield StepChunk(kind="tool_call", tool_call=call)
        yield StepChunk(kind="finish", finish_reason="tool_calls" if parser.tool_calls else "stop")


def _is_error_text(text: str) -> bool:
    """provider เดิมส่ง error ปนมาเป็นข้อความที่ขึ้นต้นด้วย \\n⚠️ หรือ \\n❌"""
    return text.startswith("\n⚠️") or text.startswith("\n❌")


_TRANSIENT_HINTS = ("429", "500", "502", "503", "504", "timeout", "timed out", "connection", "ต่อ ", "rate", "overload")


def _looks_transient(text: str) -> bool:
    low = text.lower()
    return any(h in low for h in _TRANSIENT_HINTS)
