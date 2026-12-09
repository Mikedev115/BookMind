"""
Turn layer — หนึ่งคำถาม = หนึ่ง turn: ประกอบ transcript, ครอบ tool ด้วย approval guard แล้วเรียก AgentLoop

ชั้นนี้ไม่รู้จัก tool ตัวใดเป็นพิเศษ (ชื่อ/กลุ่ม/timeout อยู่ใน tools/registry) และไม่แก้ algorithm ของ loop:
มันห่อ tool แล้วส่งเข้า loop เดิม เพราะทุก call ไปถึง tool ผ่าน run() ทางเดียว approval จึงบังคับได้ที่จุดเดียว
"""
import dataclasses
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional

from bookmind.agent.loop import AgentConfig, AgentLoop
from bookmind.agent.prompts import build_system_prompt
from bookmind.providers.shared.types import GenerationConfig, Message
from bookmind.tools.base import Tool, ToolContext, ToolResult
from bookmind.tools.registry import timeout_for
from bookmind.turn.approval import resolve_approval

DEFAULT_TOOL_TIMEOUT = 60.0  # เท่ากับ AgentConfig.tool_timeout


@dataclass
class TurnRequest:
    """ทุกอย่างที่หนึ่ง turn ใช้ — ไม่มี I/O และไม่มี state ที่ชั้นนี้เป็นเจ้าของ"""
    query: str
    history: Optional[List[Dict[str, str]]] = None
    provider: str = "llamacpp"
    model: Optional[str] = None
    persona_id: str = "default"
    tools: List[Tool] = field(default_factory=list)
    ctx: ToolContext = field(default_factory=ToolContext)
    cancel: Optional[threading.Event] = None
    max_steps: Optional[int] = None
    generation: Optional[GenerationConfig] = None
    tool_timeout: Optional[float] = None
    llm: Any = None
    cache_key: Optional[str] = None   # ชื่อบทสนทนาสำหรับ provider cache (runner คิดจาก chat_id)


class ApprovalGuard(Tool):
    """ห่อ Tool จริงเพื่อบังคับ approval ทุกเส้นทาง

    ทำไมต้องห่อ: AgentLoop เก็บ tool เป็น dict และเรียก run() จาก thread pool — ผลมีหลายทางออก
    (สำเร็จ, timeout แล้วไปเก็บทีหลัง, retry) ถ้าเช็ก approval ใน loop ต้องแตะหลายจุดและมีทางหลุด
    ห่อครั้งเดียวตรงนี้ = ไม่มี call ไหนถึง tool จริงโดยไม่ผ่าน resolve_approval และไม่ต้องแก้ loop เลย
    """

    def __init__(self, inner: Tool):
        self.inner = inner
        self.name = inner.name
        self.description = inner.description
        self.parameters = inner.parameters
        self.look_only = inner.look_only
        self.is_web = inner.is_web

    def guidance(self, args: Dict[str, Any]) -> str:
        return self.inner.guidance(args)

    def validate(self, args: Dict[str, Any]) -> Optional[str]:
        return self.inner.validate(args)

    def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        decision = resolve_approval(self.name, args)
        if not decision.allowed:
            return ToolResult(decision.reason, title="ไม่อนุมัติ", error=True)
        return self.inner.run(args, ctx)


def run_turn(request: TurnRequest) -> Iterator[Dict[str, Any]]:
    """generator ของ event: phase → event ของ loop (ไม่แปลงอะไร) → phase ปิดท้ายก่อน done"""
    # import ในฟังก์ชัน: agent.runner import ชั้นนี้อยู่ — import ข้างบนจะกลายเป็นวงกลม
    from bookmind.agent.runner import history_to_messages

    guarded = [ApprovalGuard(t) for t in request.tools]
    system_prompt, persona_generation = build_system_prompt(request.persona_id, [t.name for t in guarded])
    generation = request.generation or persona_generation
    if request.cache_key:
        generation = (dataclasses.replace(generation, cache_key=request.cache_key) if generation
                      else GenerationConfig(cache_key=request.cache_key))

    messages: List[Message] = [Message(role="system", content=system_prompt)]
    messages += history_to_messages(request.history)
    messages.append(Message(role="user", content=request.query))

    timeout = float(request.tool_timeout if request.tool_timeout is not None else DEFAULT_TOOL_TIMEOUT)
    cfg = AgentConfig(
        provider=request.provider, model_name=request.model, generation=generation, cancel=request.cancel,
        max_steps=int(request.max_steps if request.max_steps is not None else 0), tool_timeout=timeout,
        tool_timeouts={t.name: timeout_for(t.name, timeout) for t in guarded},
    )

    yield {"type": "phase", "phase": "analyzing"}
    finished = False
    loop = AgentLoop(guarded, cfg, ctx=request.ctx, llm=request.llm)
    for event in loop.run(messages):
        if event.get("type") == "done":
            yield {"type": "phase", "phase": "answering"}
            finished = True
        yield event
    if not finished:
        # loop จบด้วย error/cancel ไม่มี done — ปิด phase ให้ UI ไม่ค้างที่ analyzing
        yield {"type": "phase", "phase": "answering"}
