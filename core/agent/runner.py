"""
run_agent — จุดเข้าเดียวที่ชั้น serving เรียกใช้: ประกอบ transcript + tools + loop แล้วคืน generator ของ event

ชั้นนี้คือ "สะพาน" ระหว่าง LLM กับ RAG: ฝั่ง LLM (core/llm) ไม่รู้จัก retrieval และฝั่ง retrieval ไม่รู้จัก LLM
agent เชื่อมสองฝั่งผ่าน tool เท่านั้น
"""
import dataclasses
import hashlib
import os
import re
import threading
import uuid
from typing import Any, Callable, Dict, Iterator, List, Optional

import config
from core.agent.loop import AgentConfig, AgentLoop
from core.agent.prompts import build_system_prompt
from core.agent.spill import Spiller
from core.agent.tools import build_tools
from core.agent.tools.base import ToolContext
from core.llm.shared.types import GenerationConfig, Message

# หน้าต่างประวัติ: ไม่ใช่ "12 ข้อความล่าสุด" แบบเลื่อนทุกคำถาม — แบบนั้นเปลี่ยนต้นของ prompt ทุกครั้ง provider จึงแคช
# ประวัติไม่ได้เลย. ที่นี่จุดเริ่มขยับทีละ HISTORY_STEP ข้อความ (เลขคู่ = ยังเริ่มที่ข้อความของผู้ใช้) ขนาดหน้าต่างแกว่งระหว่าง
# KEEP..KEEP+STEP-1 และ prefix เดิมเป๊ะตลอดช่วงนั้น (Aetox: ประวัติโตแบบ append-only, ตัดเป็นก้อนเมื่อถึงเกณฑ์เท่านั้น)
HISTORY_KEEP = 12
HISTORY_STEP = 6
_CITATION = re.compile(r"\s*\[\d+\]")


def _setting(name: str, default):
    try:
        from core.database import db
        val = db.get_setting(name)
    except Exception:
        return default
    if val in (None, ""):
        return default
    try:
        return type(default)(val)
    except (TypeError, ValueError):
        return default


def history_to_messages(chat_history: Optional[List[Dict[str, str]]]) -> List[Message]:
    """ประวัติแชตจาก DB → Message (ตัดเลขอ้างอิง [n] เก่าออก เพราะเลขเริ่มนับใหม่ทุกคำถาม ไม่ตรงกับแหล่งรอบนี้)"""
    out: List[Message] = []
    history = list(chat_history or [])
    start = max(0, (len(history) - HISTORY_KEEP) // HISTORY_STEP * HISTORY_STEP)
    for m in history[start:]:
        role = "assistant" if m.get("role") in ("ai", "assistant") else "user"
        content = _CITATION.sub("", m.get("content", "") or "").strip()
        if content:
            out.append(Message(role=role, content=content))
    return out


def cache_key_for(chat_id: Optional[str]) -> str:
    """ชื่อบทสนทนาที่ส่งให้ provider จัดเส้นทางแคช — แฮชของ chat_id (ไม่ส่ง id จริง/ข้อมูลผู้ใช้); ไม่มีแชตก็สุ่ม"""
    if not chat_id:
        return str(uuid.uuid4())
    return str(uuid.UUID(hashlib.sha256(f"bookmind-cache:{chat_id}".encode()).hexdigest()[:32]))


def _default_provider() -> "tuple[str, Optional[str]]":
    from core.llm.manager import llm_manager
    provider = getattr(llm_manager, "default_provider", lambda: None)()
    model = getattr(llm_manager, "default_model", lambda: None)()
    return provider or _setting("gen_provider", os.getenv("DEFAULT_PROVIDER", "llamacpp")), model or _setting("gen_model", "") or None


def run_agent(
    query: str,
    *,
    chat_history: Optional[List[Dict[str, str]]] = None,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    persona_id: str = "default",
    use_web_search: bool = False,
    attachment_path: Optional[str] = None,
    attachment_name: Optional[str] = None,
    chat_id: Optional[str] = None,
    get_searcher: Optional[Callable[[], Any]] = None,
    max_steps: Optional[int] = None,
    tool_timeout: Optional[float] = None,
    cancel: Optional[threading.Event] = None,
    llm=None,
) -> Iterator[Dict[str, Any]]:
    """generator แบบ sync — ให้รันใน worker thread แล้วส่งต่อเป็น SSE. ตั้ง `cancel` เพื่อหยุดกลางทาง"""
    if not provider:
        provider, default_model = _default_provider()
        model = model or default_model

    tools = build_tools(use_web_search=use_web_search, has_attachment=bool(attachment_path))
    system_prompt, generation = build_system_prompt(persona_id, [t.name for t in tools])

    spill_dir = os.path.join(config.DATA_DIR, "tool-output", chat_id) if chat_id else None
    spiller = Spiller(spill_dir)
    ctx = ToolContext(
        get_searcher=get_searcher, attachment_path=attachment_path, attachment_name=attachment_name,
        spiller=spiller, cancel=cancel,
    )
    key = cache_key_for(chat_id)
    generation = dataclasses.replace(generation, cache_key=key) if generation else GenerationConfig(cache_key=key)
    cfg = AgentConfig(
        provider=provider, model_name=model, generation=generation, cancel=cancel,
        max_steps=int(max_steps if max_steps is not None else _setting("agent_max_steps", 0)),
        tool_timeout=float(tool_timeout if tool_timeout is not None else _setting("agent_tool_timeout", 60.0)),
    )

    messages: List[Message] = [Message(role="system", content=system_prompt)]
    messages += history_to_messages(chat_history)
    messages.append(Message(role="user", content=query))

    yield from AgentLoop(tools, cfg, ctx=ctx, llm=llm, spiller=spiller).run(messages)
