"""
Agent loop — วนเรียกโมเดล + tool จนโมเดลเลิกเรียก tool (แนวเดียวกับ session runner ของ OpenCode
และ Agent.RespondWithTools ของ Aetox)

    while True:
        เรียกโมเดล 1 ครั้งแบบ stream พร้อมรายการ tool          ← 1 step
        ถ้าขอเรียก tool → รันทุกตัว (ขนาน) → ต่อผลเข้า transcript → วนต่อ
        ถ้าไม่ขอ → ข้อความที่ได้คือคำตอบสุดท้าย → จบ  (โมเดลเป็นคนตัดสินว่าพอแล้ว ไม่มีรอบตายตัว)

เบรกมีแค่: ยกเลิก (cancel), repeat-wall (guards.py), และ max_steps ถ้าผู้ใช้ตั้งเอง (0 = ไม่จำกัด)

กติกาที่ยกมาจาก Aetox/OpenCode:
  • error ชั่วคราว (หลุด/timeout/429/5xx) และ completion ว่าง ไม่นับเป็น step — ถามซ้ำด้วย transcript เดิม
  • finish=length → ให้เขียนต่อ (ไม่เกิน 2 ครั้ง) ไม่นับ step
  • ถ้ารอบสุดท้ายว่างแต่เคยเขียนคำตอบไว้ในข้อความก่อนเรียก tool ให้ถือข้อความนั้นเป็นคำตอบ (narration)
  • tool พัง/เรียกผิด → ส่งข้อความ error กลับเข้า transcript ให้โมเดลแก้เอง ไม่ล้มทั้ง run
  • แต่ละ call มี deadline; เกินแล้ว "ยังทำงานอยู่" ไม่ฆ่า turn และเรียก call เดิมซ้ำเพื่อเก็บผลได้
  • ผลลัพธ์ใหญ่ถูก spill ลงไฟล์ (หัว+ท้าย+id) แทนการตัดทิ้ง; ผลเก่าถูกตัดเมื่อ transcript ยาวเกินงบ
  • step สุดท้าย (ถึง max_steps หรือ repeat-wall ชน) ปิด tool + ใส่ MAX_STEPS_PROMPT ให้สรุปเป็นข้อความอย่างเดียว
"""
import logging
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Tuple

from bookmind.agent.guards import RepeatWall, call_key
from bookmind.agent.prompts import CONTINUE_PROMPT, EMPTY_REPLY_NUDGE, MAX_STEPS_PROMPT
from bookmind.agent.spill import Spiller
from bookmind.tools.base import Tool, ToolContext, ToolResult, truncate_output
from bookmind.providers.shared.tool_stream import LLMError
from bookmind.providers.shared.types import GenerationConfig, Message, ToolCall

logger = logging.getLogger(__name__)

PRUNE_TARGET_FRACTION = 0.6   # ตัดเหลือเท่านี้ของงบ → หลายรอบถัดไปไม่ต้องตัดอีก (แคช provider ไม่แตกทุก step)
PRUNED_NOTE = "[Older tool output removed to save context. Call the tool again if you need it.]"
STILL_RUNNING = (
    "STILL RUNNING: this call did not finish within {n}s and is still working in the background. "
    "Call the same tool with the same arguments to collect its result, or continue without it."
)
WALL_HITS_BEFORE_FINAL = 3


@dataclass
class AgentConfig:
    provider: str = "llamacpp"
    model_name: Optional[str] = None
    max_steps: int = 0                 # 0 = ไม่จำกัด (ค่าเริ่มต้นเหมือน Aetox)
    generation: Optional[GenerationConfig] = None
    max_retries: int = 3               # retry ต่อ step เมื่อ error ชั่วคราว
    retry_base_delay: float = 1.0
    max_empty_retries: int = 2
    max_continuations: int = 2
    tool_timeout: float = 60.0         # deadline ต่อ tool call (วินาที)
    tool_timeouts: Dict[str, float] = field(default_factory=dict)  # deadline เฉพาะบางชื่อ tool (ทับค่านี้ทีละตัว)
    context_char_budget: int = 24000   # เกินนี้เริ่มตัดผลลัพธ์ tool เก่า (~8k tokens)
    keep_recent_tool_results: int = 3
    cancel: Optional[threading.Event] = None


class AgentLoop:
    def __init__(self, tools: List[Tool], config: AgentConfig, ctx: Optional[ToolContext] = None, llm=None,
                 spiller: Optional[Spiller] = None):
        self.tools: Dict[str, Tool] = {t.name: t for t in tools}
        self.config = config
        self.ctx = ctx or ToolContext()
        if llm is None:
            from bookmind.providers.manager import llm_manager  # lazy: loop ไม่ผูกกับการโหลดชั้น LLM ตอน import
            llm = llm_manager
        self.llm = llm
        self.spiller = spiller or self.ctx.spiller
        if self.spiller is not None:
            self.ctx.spiller = self.spiller
        if config.cancel is not None and self.ctx.cancel is None:
            self.ctx.cancel = config.cancel
        self.wall = RepeatWall()
        self._guided: set = set()
        self._pending: Dict[str, Future] = {}
        self._pool: Optional[ThreadPoolExecutor] = None
        self._sent_sources_version = -1

    # ── public ────────────────────────────────
    def run(self, messages: List[Message]) -> Iterator[Dict[str, Any]]:
        """รันบน transcript ที่ให้มา (แก้ list นี้ตรง ๆ) — yield event dict ที่มีคีย์ type"""
        self._pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="agent-tool")
        try:
            yield from self._run(messages)
        finally:
            self._pool.shutdown(wait=False, cancel_futures=False)

    def _cancelled(self) -> bool:
        return bool(self.config.cancel and self.config.cancel.is_set())

    def _run(self, messages: List[Message]) -> Iterator[Dict[str, Any]]:
        cfg = self.config
        started = time.time()
        rounds = 0                    # step ที่นับจริง (ไม่รวม retry/ถามซ้ำ)
        tool_calls_total = 0
        continuations = 0
        empty_retries = 0
        force_final = False
        last_narration = ""
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "cached_tokens": 0}
        final_finish = "stop"

        while True:
            if self._cancelled():
                yield {"type": "cancelled"}
                return
            step = rounds + 1
            last_step = force_final or (cfg.max_steps > 0 and step >= cfg.max_steps)
            yield {"type": "step_start", "step": step, "max_steps": cfg.max_steps, "final": last_step}

            request = self._prune(messages)
            if last_step:
                request = request + [Message(role="user", content=MAX_STEPS_PROMPT)]
            specs = [] if last_step else [t.spec() for t in self.tools.values()]

            text, calls, finish, step_usage = "", [], "stop", None
            failed = False
            for attempt in range(cfg.max_retries + 1):
                text, calls, finish, step_usage = "", [], "stop", None
                emitted = False
                try:
                    for chunk in self.llm.chat_stream(cfg.provider, request, specs, cfg.model_name, cfg.generation):
                        if self._cancelled():
                            yield {"type": "cancelled"}
                            return
                        if chunk.kind == "text" and chunk.text:
                            emitted = True
                            text += chunk.text
                            yield {"type": "token", "text": chunk.text, "step": step}
                        elif chunk.kind == "reasoning" and chunk.text:
                            yield {"type": "reasoning", "text": chunk.text, "step": step}
                        elif chunk.kind == "tool_call" and chunk.tool_call:
                            calls.append(chunk.tool_call)
                        elif chunk.kind == "finish":
                            finish = chunk.finish_reason or "stop"
                            step_usage = chunk.usage
                    break
                except LLMError as e:
                    if e.retryable and not emitted and attempt < cfg.max_retries:
                        delay = cfg.retry_base_delay * (2 ** attempt)
                        yield {"type": "retry", "attempt": attempt + 1, "delay": delay, "error": str(e)}
                        if self._sleep(delay):
                            yield {"type": "cancelled"}
                            return
                        continue
                    yield {"type": "error", "message": str(e), "step": step}
                    failed = True
                    break
            if failed:
                return

            if step_usage:
                for k in usage:
                    usage[k] += step_usage.get(k, 0)

            if last_step:
                calls = []  # ปิด tool แล้ว — ต่อให้โมเดลดื้อเรียกก็ไม่รัน

            # completion ว่าง (ไม่มีข้อความ ไม่มี tool call ไม่ใช่ถูกตัด): ถามซ้ำ ไม่นับ step
            if not text.strip() and not calls and finish != "length":
                if empty_retries < cfg.max_empty_retries:
                    empty_retries += 1
                    yield {"type": "retry", "attempt": empty_retries, "delay": 0, "error": "empty completion"}
                    if empty_retries == cfg.max_empty_retries:
                        messages.append(Message(role="user", content=EMPTY_REPLY_NUDGE))
                    continue
                if last_narration:
                    final_finish = "narration"   # ข้อความนั้น stream ให้ผู้ใช้เห็นไปแล้ว
                    break
                yield {"type": "error", "message": "The model returned an empty reply.", "step": step}
                return

            rounds += 1
            messages.append(Message(role="assistant", content=text, tool_calls=calls))

            if not calls:
                if finish == "length" and continuations < cfg.max_continuations:
                    continuations += 1
                    rounds -= 1                  # การต่อคำตอบไม่นับเป็น step
                    messages.append(Message(role="user", content=CONTINUE_PROMPT))
                    continue
                final_finish = finish
                break

            if text.strip():
                last_narration = text
            tool_calls_total += len(calls)
            yield from self._run_tools(calls, messages, step)
            if self._cancelled():
                yield {"type": "cancelled"}
                return
            if self.wall.hits >= WALL_HITS_BEFORE_FINAL:
                force_final = True

        yield {
            "type": "done",
            "steps": rounds,
            "tool_calls": tool_calls_total,
            "finish": final_finish,
            "duration": round(time.time() - started, 2),
            "usage": usage,
        }

    def _sleep(self, seconds: float) -> bool:
        """หลับแบบสะดุ้งตื่นเมื่อ cancel — คืน True ถ้าถูกยกเลิก"""
        ev = self.config.cancel
        if ev is None:
            time.sleep(seconds)
            return False
        return ev.wait(seconds)

    # ── tools ─────────────────────────────────
    def _run_tools(self, calls: List[ToolCall], messages: List[Message], step: int) -> Iterator[Dict[str, Any]]:
        prepared: List[Tuple[ToolCall, Optional[Tool], Optional[ToolResult], Optional[Future]]] = []
        for call in calls:
            yield {"type": "tool_call", "id": call.id, "name": call.name, "arguments": call.arguments, "step": step}
            tool, early = self._precheck(call)
            fut = None
            if early is None:
                key = call_key(call.name, call.arguments)
                fut = self._pending.get(key)           # call เดิมที่ยังค้างอยู่ → เก็บผลต่อ ไม่เริ่มงานใหม่
                if fut is None:
                    fut = self._pool.submit(self._exec, tool, call)
                    self._pending[key] = fut
            prepared.append((call, tool, early, fut))

        for call, tool, early, fut in prepared:
            if early is not None:
                res, dur = early, 0.0
            else:
                # deadline คิดต่อ call: tool ที่รู้ว่าใช้เวลานาน (TIMEOUTS ใน tools/registry) ได้เวลาของตัวเอง
                timeout = self.config.tool_timeouts.get(call.name, self.config.tool_timeout)
                res, dur = self._collect(call, fut, time.time() + timeout)
            is_web = bool(tool and tool.is_web)
            output = res.output
            if early is None and not res.metadata.get("still_running"):
                if tool is not None and tool.name not in self._guided and not res.error:
                    hint = tool.guidance(call.arguments)
                    if hint:
                        output += f"\n\n[{hint}]"
                    self._guided.add(tool.name)
                output = self.wall.record(call.name, call.arguments, output, res.error,
                                          look_only=bool(tool and tool.look_only), is_web=is_web, net_error=res.net_error)
            output = self.spiller.trim(call.name, output) if self.spiller else truncate_output(output)
            messages.append(Message(role="tool", content=output, tool_call_id=call.id, name=call.name))
            yield {
                "type": "tool_result", "id": call.id, "name": call.name,
                "title": res.title or call.name, "error": res.error,
                "duration": round(dur, 2), "step": step,
            }
        if self.ctx.sources.version != self._sent_sources_version:
            self._sent_sources_version = self.ctx.sources.version
            yield {"type": "sources", "sources": self.ctx.sources.as_list(), "total": len(self.ctx.sources)}

    def _exec(self, tool: Tool, call: ToolCall) -> Tuple[ToolResult, float]:
        t0 = time.time()
        try:
            res = tool.run(call.arguments, self.ctx)
        except Exception as e:  # tool ต้องไม่ทำให้ทั้ง run ล่ม
            logger.exception("tool %s failed", call.name)
            res = ToolResult(f"The tool {call.name} failed: {type(e).__name__}: {e}", title=f"{call.name} ผิดพลาด", error=True)
        return res, time.time() - t0

    def _collect(self, call: ToolCall, fut: Future, deadline: float) -> Tuple[ToolResult, float]:
        key = call_key(call.name, call.arguments)
        while True:
            remaining = deadline - time.time()
            try:
                res, dur = fut.result(timeout=max(0.0, min(remaining, 0.25)))
                self._pending.pop(key, None)
                return res, dur
            except FutureTimeout:
                if self._cancelled():
                    return ToolResult("Cancelled.", title="ยกเลิก", error=True), 0.0
                if remaining <= 0:
                    limit = self.config.tool_timeouts.get(call.name, self.config.tool_timeout)
                    return ToolResult(
                        STILL_RUNNING.format(n=int(limit)),
                        title=f"{call.name} ยังทำงานอยู่ (เกิน {int(limit)} วินาที)",
                        metadata={"still_running": True},
                    ), limit

    def _precheck(self, call: ToolCall) -> Tuple[Optional[Tool], Optional[ToolResult]]:
        """คืน (tool, early_result) — early_result != None แปลว่าไม่ต้องรัน ส่งข้อความนี้กลับเลย"""
        tool = self.tools.get(call.name)
        if tool is None:
            names = ", ".join(self.tools) or "(none)"
            return None, ToolResult(f"There is no tool named '{call.name}'. Available tools: {names}.",
                                    title="ไม่รู้จักเครื่องมือ", error=True)
        if call.raw_arguments is not None:
            return tool, ToolResult(
                f"The arguments could not be parsed (they must be one JSON object): {call.raw_arguments[:200]!r}. "
                "Call the tool again with valid JSON arguments.",
                title="พารามิเตอร์ผิดรูปแบบ", error=True,
            )
        problem = tool.validate(call.arguments)
        if problem:
            return tool, ToolResult(f"Invalid call to {call.name}: {problem}.", title="พารามิเตอร์ไม่ถูกต้อง", error=True)
        refused = self.wall.check(call.name, call.arguments, tool.is_web)
        if refused:
            return tool, ToolResult(refused, title="ข้ามการเรียกซ้ำ", error=True)
        return tool, None

    # ── context ───────────────────────────────
    def _prune(self, messages: List[Message]) -> List[Message]:
        """
        microcompact แบบ "ทีเดียวเป็นก้อน" (หลักการของ Aetox: MicroCompact ที่ 40% ของ window ไม่ใช่ทุก turn)

        provider แคช prefix ของ request ทุกไบต์ — การแก้ข้อความเก่าทำให้แคชแตกตั้งแต่ข้อความนั้นเป็นต้นไป
        จึงห้ามตัดทีละนิดทุก step. ที่นี่: ข้ามงบเมื่อไรก็ตัดผลเก่าทีเดียวจนเหลือ ~60% แล้วเขียนทับ transcript จริง
        (ถาวร ไม่คำนวณใหม่ทุกรอบ) — step ถัดไปได้ prefix เดิมเป๊ะจนกว่าจะข้ามงบอีกครั้ง
        """
        budget = self.config.context_char_budget
        total = sum(len(m.content) for m in messages)
        if total <= budget:
            return messages
        target = int(budget * PRUNE_TARGET_FRACTION)
        tool_idx = [i for i, m in enumerate(messages) if m.role == "tool" and m.content != PRUNED_NOTE]
        protect = set(tool_idx[-self.config.keep_recent_tool_results:])
        pruned = False
        for i in tool_idx:
            if total <= target:
                break
            if i in protect:
                continue
            m = messages[i]
            total -= max(0, len(m.content) - len(PRUNED_NOTE))
            messages[i] = Message(role="tool", content=PRUNED_NOTE, tool_call_id=m.tool_call_id, name=m.name)
            pruned = True
        if pruned:
            self.ctx.sources.forget_shown()   # ข้อความที่เพิ่งถูกตัดออก ไม่ใช่ "ของที่เคยส่งแล้ว" อีกต่อไป
        return messages
