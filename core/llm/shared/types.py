from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, List, Dict, Any


class ProviderName(str, Enum):
    """
    LEGACY: ชื่อ provider แบบ enum — ตอนนี้ provider คือ "id string" ใน registry (core/llm/registry.py)
    enum นี้ยังอยู่เพื่อโค้ดเก่า และยอมรับ id อะไรก็ได้ (เช่น custom provider) ผ่าน _missing_
    เช่น ProviderName("my-vllm") == "my-vllm"
    """
    GEMINI = "gemini"
    LLAMACPP = "llamacpp"
    OLLAMA = "ollama"
    OPENROUTER = "openrouter"
    GROQ = "groq"
    OPENAI = "openai"
    ANTHROPIC = "anthropic"

    @classmethod
    def _missing_(cls, value):
        if isinstance(value, str) and value.strip():
            value = value.strip().lower()
            for member in cls:
                if member.value == value:
                    return member
            obj = str.__new__(cls, value)
            obj._name_ = value.upper().replace("-", "_")
            obj._value_ = value
            return obj
        return None


def provider_id(provider) -> str:
    """รับ ProviderName หรือ str แล้วคืน id เป็น str เสมอ"""
    return str(getattr(provider, "value", provider)).strip().lower()


@dataclass
class GenerationConfig:
    temperature: float = 0.3
    max_tokens: Optional[int] = 4096
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    stop_sequences: List[str] = field(default_factory=list)
    # ชื่อ "บทสนทนา" สำหรับ provider ที่จัดเส้นทางแคชตามบทสนทนา (OpenAI prompt_cache_key / OpenRouter session_id)
    # สุ่มต่อแชต ไม่มีข้อมูลผู้ใช้ — ดู core/llm/shared/cache.py
    cache_key: Optional[str] = None


@dataclass
class ToolSpec:
    """คำอธิบาย tool ที่ส่งให้โมเดล (JSON Schema แบบเดียวกับ OpenAI function calling)"""
    name: str
    description: str
    parameters: Dict[str, Any] = field(default_factory=lambda: {"type": "object", "properties": {}})


@dataclass
class ToolCall:
    """tool call ที่โมเดลขอให้รัน"""
    id: str
    name: str
    arguments: Dict[str, Any] = field(default_factory=dict)
    # ข้อความดิบของ arguments กรณีที่ parse เป็น JSON ไม่ได้ (ให้โมเดลแก้เองรอบถัดไป)
    raw_arguments: Optional[str] = None


@dataclass
class Message:
    role: str  # 'system', 'user', 'assistant', 'tool'
    content: str = ""
    # assistant: tool call ที่โมเดลขอ / tool: ผลลัพธ์ของ call นั้น
    tool_calls: List[ToolCall] = field(default_factory=list)
    tool_call_id: Optional[str] = None
    name: Optional[str] = None
