"""
เทส turn layer: approval gate (tool ที่ถูกปฏิเสธต้องไม่รันจริง, ชื่อที่ไม่รู้จักถูกปฏิเสธ,
read-only ผ่าน, tool ที่เขียนได้ถูกปฏิเสธ) และ run_turn ที่ส่ง event ของ loop ออกไปพร้อม phase
— ไม่ใช้โมเดลหรือเครือข่ายจริง
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bookmind.providers.shared.tool_stream import StepChunk
from bookmind.providers.shared.types import ToolCall
from bookmind.tools.base import Tool, ToolContext, ToolResult
from bookmind.turn import approval as approval_mod
from bookmind.turn.approval import resolve_approval
from bookmind.turn.executor import TurnRequest, run_turn


class RecordingTool(Tool):
    """tool ปลอมที่จดทุกครั้งที่ run จริง — ใช้พิสูจน์ว่า gate ปฏิเสธก่อนถึงตัว tool"""
    name = "search_books"          # ชื่อของ tool read-only จริง เพื่อให้ผลขึ้นกับนโยบาย ไม่ใช่การมีอยู่ของ class
    description = "test tool"
    parameters = {"type": "object", "properties": {}}

    def __init__(self, name=None):
        if name:                       # ไม่ส่งมา = ใช้ชื่อจาก class (ให้ subclass ตั้งชื่อของตัวเองได้)
            self.name = name
        self.calls = []

    def run(self, args, ctx):
        self.calls.append(args)
        return ToolResult("ok", title="ok")


class ScriptedLLM:
    """โมเดลจำลอง: แต่ละ step คืน (ข้อความ, tool calls, finish) ตามสคริปต์"""

    def __init__(self, steps):
        self.steps = list(steps)
        self.requests = []

    def chat_stream(self, provider, messages, tools, model_name, config):
        self.requests.append((list(messages), list(tools or [])))
        text, calls, finish = self.steps.pop(0)
        if text:
            yield StepChunk(kind="text", text=text)
        for c in calls:
            yield StepChunk(kind="tool_call", tool_call=c)
        yield StepChunk(kind="finish", finish_reason=finish)


def call(name, args, cid="c1"):
    return ToolCall(id=cid, name=name, arguments=args)


def run(steps, tools, **kw):
    """(events, llm) ของหนึ่ง turn — provider/model ปลอมเพื่อไม่แตะ llm_manager"""
    llm = ScriptedLLM(steps)
    request = TurnRequest(query="ถาม", tools=tools, ctx=ToolContext(), provider="prov", llm=llm, **kw)
    return list(run_turn(request)), llm


# ── approval policy ───────────────────────────
def test_a_read_only_tool_is_allowed():
    assert resolve_approval("search_books", {"query": "นิสัย"}).allowed
    assert resolve_approval("read_output", {"id": "a"}).allowed


def test_an_unknown_tool_name_is_denied():
    decision = resolve_approval("delete_the_library", {})
    assert not decision.allowed and "no tool named" in decision.reason


def test_a_tool_that_could_write_is_denied(monkeypatch):
    class Writer(RecordingTool):
        name = "write_thing"
        look_only = False

    monkeypatch.setitem(approval_mod.CATALOG, "write_thing", Writer)
    decision = resolve_approval("write_thing", {})
    assert not decision.allowed and "change data" in decision.reason


# ── the gate actually stops calls ─────────────
def test_a_denied_tool_never_executes_and_the_model_is_told(monkeypatch):
    class Writer(RecordingTool):
        name = "write_thing"
        look_only = False

    tool = Writer()
    monkeypatch.setitem(approval_mod.CATALOG, "write_thing", Writer)
    events, llm = run([("", [call("write_thing", {"x": 1})], "tool_calls"), ("จบ", [], "stop")], [tool])

    assert tool.calls == []                                   # ไม่ถึงตัว tool เลย
    result = next(e for e in events if e["type"] == "tool_result")
    assert result["error"] is True and result["title"] == "ไม่อนุมัติ"
    tool_message = next(m for m in llm.requests[1][0] if m.role == "tool")
    assert "change data" in tool_message.content
    assert events[-1]["type"] == "done"


def test_a_tool_with_an_unknown_name_never_executes():
    tool = RecordingTool(name="not_a_real_tool")
    events, _ = run([("", [call("not_a_real_tool", {})], "tool_calls"), ("จบ", [], "stop")], [tool])
    assert tool.calls == []
    assert next(e for e in events if e["type"] == "tool_result")["error"] is True
    assert events[-1]["type"] == "done"


def test_an_allowed_tool_runs():
    tool = RecordingTool()
    events, _ = run([("", [call("search_books", {"query": "x"})], "tool_calls"), ("ตอบ", [], "stop")], [tool])
    assert tool.calls == [{"query": "x"}]
    assert next(e for e in events if e["type"] == "tool_result")["error"] is False


# ── phase events + the loop's own events pass through ──
def test_run_turn_brackets_the_loop_with_phase_events_and_ends_with_done():
    events, _ = run([("สวัสดี", [], "stop")], [RecordingTool()])
    phases = [e["phase"] for e in events if e["type"] == "phase"]
    assert phases == ["analyzing", "answering"]
    assert events[0] == {"type": "phase", "phase": "analyzing"}
    assert events[-1]["type"] == "done"
    assert [e["type"] for e in events].count("token") == 1


def test_run_turn_ends_with_answering_phase_when_the_loop_fails():
    from bookmind.providers.shared.tool_stream import LLMError

    class FailingLLM:
        def chat_stream(self, provider, messages, tools, model_name, config):
            raise LLMError("key ผิด", retryable=False)
            yield StepChunk(kind="finish", finish_reason="stop")

    request = TurnRequest(query="ถาม", tools=[], ctx=ToolContext(), provider="prov", llm=FailingLLM())
    events = list(run_turn(request))
    assert events[0]["phase"] == "analyzing"
    assert events[-1] == {"type": "phase", "phase": "answering"}     # ไม่มี done → ยังปิด phase
    assert "error" in [e["type"] for e in events]
