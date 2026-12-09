from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any


def provider_id(provider) -> str:
    """รับ provider (id string) แล้วคืน id เป็น str เสมอ"""
    return str(provider).strip().lower()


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
