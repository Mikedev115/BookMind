"""Tests for the serving layer: agent_event_generator + ChatService.run_agent_stream with a fake run_agent."""
import asyncio
import json
import os
import sys
import threading
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import bookmind.api.chat_service as chat_service_module  # noqa: E402
from bookmind.api.sse_handlers import agent_event_generator  # noqa: E402
from bookmind.platform import db as database  # noqa: E402


@pytest.fixture()
def db(tmp_path, monkeypatch):
    """Isolated SQLite DB per test."""
    monkeypatch.setattr(database, "DB_PATH", str(tmp_path / "test.db"))
    database.db.init_db()
    return database.db


@pytest.fixture()
def fake_agent(monkeypatch):
    """Install a fake run_agent; returns a holder with the captured call kwargs."""
    holder = type("Holder", (), {"calls": [], "events": [], "fn": None})()

    def run_agent(query, **kwargs):
        holder.calls.append({"query": query, **kwargs})
        if holder.fn:
            yield from holder.fn(query, **kwargs)
        else:
            yield from holder.events

    monkeypatch.setattr(chat_service_module, "run_agent", run_agent)
    return holder


def collect(**kwargs):
    async def go():
        out = []
        async for item in agent_event_generator(**kwargs):
            out.append((item["event"], json.loads(item["data"])))
        return out
    return asyncio.run(go())


def names(events):
    return [e for e, _ in events]


FULL_RUN = [
    {"type": "step_start", "step": 1, "max_steps": 0, "final": False},
    {"type": "token", "text": "I will search.", "step": 1},
    {"type": "tool_call", "id": "c1", "name": "search_books", "arguments": {"query": "x"}, "step": 1},
    {"type": "tool_result", "id": "c1", "name": "search_books", "title": "ค้นหนังสือ", "error": False, "duration": 0.5, "step": 1},
    {"type": "sources", "sources": [{"rank": 1, "title": "A", "text": "t", "score": 0.9, "url": None, "kind": "book"}], "total": 1},
    {"type": "step_start", "step": 2, "max_steps": 0, "final": False},
    {"type": "reasoning", "text": "hmm", "step": 2},
    {"type": "token", "text": "Answer ", "step": 2},
    {"type": "token", "text": "[1]", "step": 2},
    {"type": "done", "steps": 2, "tool_calls": 1, "finish": "stop", "duration": 1.2, "usage": {"total_tokens": 10}},
]


def test_event_mapping_order_and_names(db, fake_agent):
    fake_agent.events = FULL_RUN
    events = collect(query="hello", provider="llamacpp", model="m")
    assert names(events) == [
        "chat_id", "session_init", "status",
        "step_start", "token", "tool_call", "tool_result", "sources",
        "step_start", "reasoning", "token", "token", "done",
    ]
    done = events[-1][1]
    assert done["provider"] == "llamacpp" and done["model"] == "m"
    assert done["steps"] == 2 and done["tool_calls"] == 1 and done["finish"] == "stop"
    assert "total_time" in done
    sources = [d for e, d in events if e == "sources"][0]
    assert sources["total"] == 1 and sources["sources"][0]["rank"] == 1
    result = [d for e, d in events if e == "tool_result"][0]
    assert result["title"] == "ค้นหนังสือ" and result["duration"] == 0.5


def test_persistence_user_and_final_ai_message(db, fake_agent):
    fake_agent.events = FULL_RUN
    events = collect(query="hello", provider="llamacpp", model="m")
    chat_id = events[0][1]["chat_id"]
    msgs = db.get_messages(chat_id)
    assert [m["role"] for m in msgs] == ["user", "ai"]
    assert msgs[0]["content"] == "hello"
    # narration written before the tool call is not part of the persisted answer
    assert msgs[1]["content"] == "Answer [1]"
    meta = json.loads(msgs[1]["metadata"])
    assert meta["steps"] == 2 and meta["tool_calls"] == 1 and meta["duration"] == 1.2
    assert meta["sources"][0]["title"] == "A" and meta["total_sources"] == 1
    assert meta["timeline"][0]["name"] == "search_books" and meta["timeline"][0]["arguments"] == {"query": "x"}


def test_history_excludes_current_message_and_defaults(db, fake_agent):
    db.create_chat("chat-1", "t")
    db.add_message("chat-1", "user", "q1")
    db.add_message("chat-1", "ai", "a1")
    fake_agent.events = [{"type": "done", "steps": 1, "tool_calls": 0, "finish": "stop", "duration": 0.1, "usage": {}}]
    collect(query="q2", provider="p", model=None, chat_id="chat-1", persona_id="default",
            temp_file_path="/tmp/f.txt", temp_file_name="f.txt", use_web_search=True)
    call = fake_agent.calls[0]
    assert [m["content"] for m in call["chat_history"]] == ["q1", "a1"]
    assert call["use_web_search"] is True
    assert call["attachment_path"] == "/tmp/f.txt" and call["attachment_name"] == "f.txt"
    assert call["chat_id"] == "chat-1" and call["provider"] == "p"
    assert callable(call["get_searcher"]) and isinstance(call["cancel"], threading.Event)
    assert call["max_steps"] == 0


def test_max_steps_comes_from_settings(db, fake_agent):
    db.set_setting("agent_max_steps", 7)
    fake_agent.events = [{"type": "done", "steps": 1, "tool_calls": 0, "finish": "stop", "duration": 0, "usage": {}}]
    collect(query="q", provider="p")
    assert fake_agent.calls[0]["max_steps"] == 7


def test_sources_accumulate_across_events(db, fake_agent):
    fake_agent.events = [
        {"type": "sources", "sources": [{"rank": 1, "title": "A", "text": "", "score": 1, "url": None, "kind": "book"}], "total": 1},
        {"type": "sources", "sources": [{"rank": 2, "title": "W", "text": "", "score": 1, "url": "https://x", "kind": "web"}], "total": 2},
        {"type": "token", "text": "ok", "step": 1},
        {"type": "done", "steps": 1, "tool_calls": 2, "finish": "stop", "duration": 0, "usage": {}},
    ]
    events = collect(query="q", provider="p")
    src = [d for e, d in events if e == "sources"]
    assert [s["total"] for s in src] == [1, 2]
    meta = json.loads(db.get_messages(events[0][1]["chat_id"])[1]["metadata"])
    assert [s["rank"] for s in meta["sources"]] == [1, 2]


def test_error_and_retry_events_forwarded_and_done_synthesized(db, fake_agent):
    fake_agent.events = [
        {"type": "retry", "attempt": 1, "delay": 1.0, "error": "conn reset"},
        {"type": "error", "message": "model offline"},
    ]
    events = collect(query="q", provider="p")
    assert names(events)[3:] == ["retry", "error", "done"]
    assert events[-1][1]["finish"] == "error"
    # no answer text -> no AI message persisted, user message kept
    assert [m["role"] for m in db.get_messages(events[0][1]["chat_id"])] == ["user"]


def test_runner_exception_becomes_error_event(db, fake_agent):
    def boom(query, **kw):
        yield {"type": "token", "text": "partial", "step": 1}
        raise RuntimeError("kaboom")
    fake_agent.fn = boom
    events = collect(query="q", provider="p")
    assert "error" in names(events) and names(events)[-1] == "done"
    err = [d for e, d in events if e == "error"][0]
    assert "kaboom" in err["message"]
    msgs = db.get_messages(events[0][1]["chat_id"])
    assert msgs[1]["content"] == "partial"      # partial answer is kept


def test_cancelled_event_persists_partial(db, fake_agent):
    fake_agent.events = [
        {"type": "token", "text": "half", "step": 1},
        {"type": "cancelled"},
    ]
    events = collect(query="q", provider="p")
    assert names(events)[-2:] == ["cancelled", "done"]
    assert events[-1][1]["finish"] == "cancelled"
    msgs = db.get_messages(events[0][1]["chat_id"])
    assert msgs[1]["content"] == "half"
    assert json.loads(msgs[1]["metadata"])["finish"] == "cancelled"


def test_client_disconnect_sets_cancel_and_keeps_partial(db, fake_agent):
    stopped = threading.Event()
    seen_cancel = {}

    def endless(query, *, cancel, **kw):
        seen_cancel["ev"] = cancel
        i = 0
        try:
            while not cancel.is_set():
                yield {"type": "token", "text": f"t{i} ", "step": 1}
                i += 1
                time.sleep(0.01)
        finally:
            stopped.set()
    fake_agent.fn = endless

    async def go():
        agen = agent_event_generator(query="q", provider="p")
        got = []
        async for item in agen:
            got.append(item["event"])
            if got.count("token") >= 3:
                break                      # the SSE client went away
        await agen.aclose()
        return got

    got = asyncio.run(go())
    assert got.count("token") == 3
    assert stopped.wait(2), "runner thread was not told to stop"
    assert seen_cancel["ev"].is_set()
    chats = db.get_chats()
    msgs = db.get_messages(chats[0]["id"])
    assert msgs[-1]["role"] == "ai" and msgs[-1]["content"].startswith("t0 t1 t2")
    assert json.loads(msgs[-1]["metadata"])["finish"] == "cancelled"


def test_tokens_stream_incrementally_through_thread_bridge(db, fake_agent):
    """First token must reach the consumer long before the runner finishes."""
    def slow(query, **kw):
        yield {"type": "token", "text": "first", "step": 1}
        time.sleep(0.4)
        yield {"type": "token", "text": "second", "step": 1}
        yield {"type": "done", "steps": 1, "tool_calls": 0, "finish": "stop", "duration": 0.4, "usage": {}}
    fake_agent.fn = slow

    async def go():
        t0 = time.time()
        first_at = None
        async for item in agent_event_generator(query="q", provider="p"):
            if item["event"] == "token" and first_at is None:
                first_at = time.time() - t0
        return first_at
    assert asyncio.run(go()) < 0.3
