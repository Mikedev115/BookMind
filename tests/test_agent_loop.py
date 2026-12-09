"""
เทส agent loop + ตัว parse tool call โดยไม่ต้องใช้โมเดลจริง
รัน:  .venv/bin/python -m pytest tests/test_agent_loop.py -q
"""
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bookmind.agent.loop import AgentConfig, AgentLoop
from bookmind.agent.spill import Spiller
from bookmind.tools.base import Tool, ToolContext, ToolResult
from bookmind.providers.shared.tool_stream import LLMError, StepChunk, TextStreamParser, prompted_messages
from bookmind.providers.shared.types import Message, ToolCall, ToolSpec


# ── TextStreamParser ───────────────────────────
def _collect(parser, pieces):
    out = []
    for p in pieces:
        out += list(parser.feed(p))
    out += list(parser.finish())
    text = "".join(t for k, t in out if k == "text")
    reasoning = "".join(t for k, t in out if k == "reasoning")
    return text, reasoning


def test_parser_plain_text_passthrough():
    text, reasoning = _collect(TextStreamParser(), ["สวัสดี", "ครับ"])
    assert text == "สวัสดีครับ" and reasoning == ""


def test_parser_splits_think_and_text_across_chunk_boundaries():
    text, reasoning = _collect(TextStreamParser(), ["<thi", "nk>คิดก่อน</th", "ink>คำ", "ตอบ"])
    assert reasoning == "คิดก่อน" and text == "คำตอบ"


def test_parser_extracts_tool_call_split_mid_tag():
    p = TextStreamParser()
    text, _ = _collect(p, ['ขอค้นก่อน<tool_', 'call>{"name": "search_books", "argu', 'ments": {"query": "นิสัย"}}</tool_call>'])
    assert text == "ขอค้นก่อน"
    assert len(p.tool_calls) == 1 and p.tool_calls[0].name == "search_books"
    assert p.tool_calls[0].arguments == {"query": "นิสัย"}


def test_parser_keeps_bad_json_for_self_correction():
    p = TextStreamParser()
    _collect(p, ["<tool_call>{name: oops}</tool_call>"])
    assert len(p.tool_calls) == 1 and p.tool_calls[0].raw_arguments is not None


def test_parser_lone_angle_bracket_is_text():
    text, _ = _collect(TextStreamParser(), ["a < b และ 3<4"])
    assert text == "a < b และ 3<4"


def test_parser_can_leave_tool_call_tags_alone():
    text, _ = _collect(TextStreamParser(parse_tool_calls=False), ["<tool_call>x</tool_call>"])
    assert "<tool_call>" in text


def test_prompted_messages_roundtrip_tool_turns():
    tools = [ToolSpec(name="t", description="d")]
    msgs = [
        Message(role="system", content="sys"),
        Message(role="user", content="q"),
        Message(role="assistant", content="", tool_calls=[ToolCall(id="1", name="t", arguments={"a": 1})]),
        Message(role="tool", content="r1", tool_call_id="1", name="t"),
        Message(role="tool", content="r2", tool_call_id="2", name="t"),
    ]
    out = prompted_messages(msgs, tools)
    assert "<tools>" in out[0]["content"]
    assert "<tool_call>" in out[2]["content"]
    assert out[3]["role"] == "user" and out[3]["content"].count("<tool_response>") == 2


# ── AgentLoop ──────────────────────────────────
class ScriptedLLM:
    """โมเดลจำลอง: แต่ละ step คืนตามสคริปต์; Exception = ล้มเหลวใน step นั้น"""

    def __init__(self, steps):
        self.steps = list(steps)
        self.requests = []

    def chat_stream(self, provider, messages, tools, model_name, config):
        self.requests.append((list(messages), list(tools or [])))
        step = self.steps.pop(0)
        if isinstance(step, Exception):
            raise step
        text, calls, finish = step
        if text:
            yield StepChunk(kind="text", text=text)
        for c in calls:
            yield StepChunk(kind="tool_call", tool_call=c)
        yield StepChunk(kind="finish", finish_reason=finish)


class EchoTool(Tool):
    name = "echo"
    description = "echo"
    parameters = {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]}

    def __init__(self, guidance=""):
        self.calls = []
        self._guidance = guidance

    def guidance(self, args):
        return self._guidance

    def run(self, args, ctx):
        self.calls.append(args)
        rank = ctx.sources.add(f"เนื้อหา {args['q']}", title="หนังสือ", score=0.9)
        return ToolResult(f"[{rank}] result of {args['q']}", title=f"echo {args['q']}")


def call(name, args, cid="c1"):
    return ToolCall(id=cid, name=name, arguments=args)


def types(events):
    return [e["type"] for e in events]


def run(loop, query="ถาม"):
    messages = [Message(role="system", content="s"), Message(role="user", content=query)]
    return list(loop.run(messages)), messages


def make_loop(llm, tools=None, **cfg):
    cfg.setdefault("retry_base_delay", 0)
    return AgentLoop(tools or [EchoTool()], AgentConfig(**cfg), llm=llm)


def test_loop_answers_directly_without_tools():
    events, _ = run(make_loop(ScriptedLLM([("สวัสดีครับ", [], "stop")])))
    assert types(events) == ["step_start", "token", "done"]
    assert events[-1]["steps"] == 1 and events[-1]["tool_calls"] == 0


def test_loop_calls_tool_then_answers_using_result():
    llm = ScriptedLLM([("", [call("echo", {"q": "นิสัย"})], "tool_calls"), ("ตอบ [1]", [], "stop")])
    events, messages = run(make_loop(llm))
    assert types(events).count("tool_call") == 1 and types(events).count("tool_result") == 1
    assert "sources" in types(events)
    assert events[-1]["steps"] == 2
    second_request = llm.requests[1][0]
    assert second_request[-1].role == "tool" and "result of นิสัย" in second_request[-1].content
    assert messages[-1].content == "ตอบ [1]"


def test_loop_is_unlimited_by_default_and_keeps_going_while_model_calls_tools():
    steps = [("", [call("echo", {"q": str(i)}, str(i))], "tool_calls") for i in range(30)] + [("จบ", [], "stop")]
    events, _ = run(make_loop(ScriptedLLM(steps)))
    assert events[-1]["steps"] == 31 and events[-1]["tool_calls"] == 30


def test_loop_runs_parallel_calls_in_one_step_and_keeps_call_order():
    tool = EchoTool()
    llm = ScriptedLLM([
        ("", [call("echo", {"q": "a"}, "1"), call("echo", {"q": "b"}, "2")], "tool_calls"),
        ("จบ", [], "stop"),
    ])
    _, messages = run(make_loop(llm, [tool]))
    assert sorted(c["q"] for c in tool.calls) == ["a", "b"]
    assert [m.tool_call_id for m in messages if m.role == "tool"] == ["1", "2"]


def test_loop_cap_disables_tools_and_adds_summary_prompt_on_last_step():
    llm = ScriptedLLM([("", [call("echo", {"q": "a"})], "tool_calls"), ("สรุปเท่าที่มี", [], "stop")])
    events, _ = run(make_loop(llm, max_steps=2))
    last_messages, last_tools = llm.requests[-1]
    assert last_tools == [] and "step limit" in last_messages[-1].content
    assert events[-1]["steps"] == 2


def test_loop_ignores_tool_calls_on_final_step():
    tool = EchoTool()
    # โมเดลดื้อเรียก tool ทั้งที่ปิดแล้ว → ไม่รัน, นับเป็นคำตอบว่าง แล้วถามซ้ำ
    llm = ScriptedLLM([("", [call("echo", {"q": "x"})], "tool_calls"), ("สรุปให้", [], "stop")])
    events, _ = run(make_loop(llm, [tool], max_steps=1))
    assert tool.calls == [] and events[-1]["type"] == "done" and "retry" in types(events)


def test_loop_unknown_tool_and_bad_args_are_fed_back_not_fatal():
    llm = ScriptedLLM([("", [call("nope", {}, "1"), call("echo", {}, "2")], "tool_calls"), ("ok", [], "stop")])
    events, messages = run(make_loop(llm))
    results = [m.content for m in messages if m.role == "tool"]
    assert "no tool named 'nope'" in results[0] and "missing required parameter" in results[1]
    assert events[-1]["type"] == "done"


def test_loop_tool_exception_becomes_error_result():
    class Boom(EchoTool):
        def run(self, args, ctx):
            raise RuntimeError("พัง")

    llm = ScriptedLLM([("", [call("echo", {"q": "a"})], "tool_calls"), ("ขออภัย", [], "stop")])
    events, messages = run(make_loop(llm, [Boom()]))
    assert "failed" in next(m for m in messages if m.role == "tool").content
    assert [e for e in events if e["type"] == "tool_result"][0]["error"] is True


def test_loop_guidance_arrives_once_with_first_result():
    tool = EchoTool(guidance="TOOL-GUIDANCE")
    steps = [("", [call("echo", {"q": "a"}, "1")], "tool_calls"), ("", [call("echo", {"q": "b"}, "2")], "tool_calls"), ("จบ", [], "stop")]
    _, messages = run(make_loop(ScriptedLLM(steps), [tool]))
    tool_msgs = [m.content for m in messages if m.role == "tool"]
    assert "TOOL-GUIDANCE" in tool_msgs[0] and "TOOL-GUIDANCE" not in tool_msgs[1]


def test_repeat_wall_stops_third_identical_failing_call_and_forces_final_answer():
    class Fails(EchoTool):
        def run(self, args, ctx):
            self.calls.append(args)
            return ToolResult("nope", title="fail", error=True)

    tool = Fails()
    same = lambda i: ("", [call("echo", {"q": "เดิม"}, str(i))], "tool_calls")
    llm = ScriptedLLM([same(i) for i in range(1, 7)] + [("สรุป", [], "stop")])
    events, messages = run(make_loop(llm, [tool]))
    assert len(tool.calls) == 2                                # ครั้งที่ 3 เป็นต้นไปไม่รัน
    assert events[-1]["type"] == "done"
    assert llm.requests[-1][1] == []                           # wall ชนครบ → step สุดท้ายปิด tool


def test_repeat_wall_notes_a_look_that_returns_the_same_thing_three_times():
    steps = [("", [call("echo", {"q": "เดิม"}, str(i))], "tool_calls") for i in range(3)] + [("จบ", [], "stop")]
    _, messages = run(make_loop(ScriptedLLM(steps)))
    last = [m.content for m in messages if m.role == "tool"][-1]
    assert "same result each time" in last


def test_loop_retries_transient_error_without_spending_a_step():
    llm = ScriptedLLM([LLMError("timeout", retryable=True), ("ได้แล้ว", [], "stop")])
    events, _ = run(make_loop(llm, max_steps=1))
    assert "retry" in types(events) and events[-1]["type"] == "done" and events[-1]["steps"] == 1


def test_loop_stops_on_non_retryable_error():
    events, _ = run(make_loop(ScriptedLLM([LLMError("key ผิด", retryable=False)])))
    assert events[-1]["type"] == "error" and "key ผิด" in events[-1]["message"]


def test_loop_empty_completion_is_asked_again_then_fails_clearly():
    events, _ = run(make_loop(ScriptedLLM([("", [], "stop")] * 3)))
    assert types(events).count("retry") == 2 and events[-1]["type"] == "error"


def test_loop_empty_final_reply_after_narration_keeps_the_narration():
    llm = ScriptedLLM([("คำตอบอยู่ตรงนี้", [call("echo", {"q": "a"})], "tool_calls")] + [("", [], "stop")] * 3)
    events, _ = run(make_loop(llm))
    assert events[-1]["type"] == "done" and events[-1]["finish"] == "narration"


def test_loop_continues_when_output_truncated_without_spending_a_step():
    llm = ScriptedLLM([("ครึ่งแรก", [], "length"), ("ครึ่งหลัง", [], "stop")])
    events, _ = run(make_loop(llm, max_steps=1))
    assert "".join(e["text"] for e in events if e["type"] == "token") == "ครึ่งแรกครึ่งหลัง"
    assert events[-1]["type"] == "done"


def test_loop_prunes_old_tool_results_when_context_is_large():
    big = "x" * 5000

    class Big(EchoTool):
        def run(self, args, ctx):
            return ToolResult(big, title="big")

    llm = ScriptedLLM([("", [call("echo", {"q": str(i)}, str(i))], "tool_calls") for i in range(5)] + [("จบ", [], "stop")])
    run(make_loop(llm, [Big()], context_char_budget=12000, keep_recent_tool_results=1))
    tool_contents = [m.content for m in llm.requests[-1][0] if m.role == "tool"]
    assert tool_contents[-1] == big and any("removed" in c for c in tool_contents[:-1])


def test_loop_spills_oversized_result_to_file_and_read_output_can_page_it(tmp_path):
    from bookmind.tools.attachment import ReadOutputTool

    huge = "".join(f"line {i}\n" for i in range(3000))

    class Huge(EchoTool):
        def run(self, args, ctx):
            return ToolResult(huge, title="huge")

    spiller = Spiller(str(tmp_path), limit=2000)
    llm = ScriptedLLM([("", [call("echo", {"q": "a"})], "tool_calls"), ("จบ", [], "stop")])
    loop = AgentLoop([Huge(), ReadOutputTool()], AgentConfig(retry_base_delay=0), llm=llm, spiller=spiller)
    _, messages = run(loop)
    out = next(m.content for m in messages if m.role == "tool")
    assert len(out) < 2600 and "full output saved as" in out and out.rstrip().endswith("line 2999\n".rstrip())
    ident = out.split("saved as '")[1].split("'")[0]
    page = ReadOutputTool().run({"id": ident, "offset": 100}, ToolContext(spiller=spiller))
    assert not page.error and page.output.startswith(huge[100:110])
    assert ReadOutputTool().run({"id": "../../etc/passwd"}, ToolContext(spiller=spiller)).error


def test_loop_slow_tool_is_reported_still_running_and_second_call_collects_it():
    release = threading.Event()

    class Slow(EchoTool):
        def run(self, args, ctx):
            self.calls.append(args)
            release.wait(5)
            return ToolResult("slow result", title="slow")

    tool = Slow()
    llm = ScriptedLLM([
        ("", [call("echo", {"q": "x"}, "1")], "tool_calls"),
        ("", [call("echo", {"q": "x"}, "2")], "tool_calls"),
        ("จบ", [], "stop"),
    ])
    loop = make_loop(llm, [tool], tool_timeout=0.3)
    messages = [Message(role="system", content="s"), Message(role="user", content="q")]
    events = []
    for ev in loop.run(messages):
        events.append(ev)
        if ev["type"] == "tool_result" and ev["id"] == "1":
            release.set()  # ปล่อยให้งานที่ค้างเสร็จก่อนที่ call ที่ 2 จะมาเก็บผล
    results = [m.content for m in messages if m.role == "tool"]
    assert results[0].startswith("STILL RUNNING") and "slow result" in results[1]
    assert len(tool.calls) == 1                                # ไม่เริ่มงานซ้ำ


def test_loop_cancel_stops_between_steps():
    cancel = threading.Event()

    class Cancelling(EchoTool):
        def run(self, args, ctx):
            cancel.set()
            return super().run(args, ctx)

    llm = ScriptedLLM([("", [call("echo", {"q": "a"})], "tool_calls"), ("ไม่ควรถึงตรงนี้", [], "stop")])
    events, _ = run(make_loop(llm, [Cancelling()], cancel=cancel))
    assert events[-1]["type"] == "cancelled" and len(llm.requests) == 1


def test_net_down_guard_turns_web_tools_off_after_three_network_failures():
    class Web(EchoTool):
        name = "fetch"
        is_web = True

        def run(self, args, ctx):
            self.calls.append(args)
            return ToolResult("unreachable", title="net", error=True, net_error=True)

    tool = Web()
    steps = [("", [call("fetch", {"q": str(i)}, str(i))], "tool_calls") for i in range(6)] + [("จบ", [], "stop")]
    run(make_loop(ScriptedLLM(steps), [tool]))
    assert len(tool.calls) == 3                                # หลัง 3 ครั้งติดกัน ไม่ยิงเน็ตอีก
