"""
SSE handler - wraps the agent run with SSE formatting and DB persistence.

Events sent to the browser (SSE event name == agent event `type` unless noted):
  chat_id, session_init, status            - sent by this module
  step_start, token, reasoning, tool_call, tool_result, sources, retry, error, cancelled, done
"""
import json
import threading
from contextlib import aclosing
import time
import uuid
from typing import Any, Dict, List, Optional

from bookmind.platform.db import db
from bookmind.api.chat_service import chat_service


def _sse(event: str, data: Dict[str, Any]) -> Dict[str, str]:
    return {"event": event, "data": json.dumps(data, ensure_ascii=False, default=str)}


def _int_setting(key: str, default: int = 0) -> int:
    try:
        return max(0, int(float(db.get_setting(key, default))))
    except (TypeError, ValueError):
        return default


class _RunState:
    """Accumulates what the browser sees so the final AI message can be persisted."""

    def __init__(self):
        self.step_text: Dict[int, str] = {}
        self.tool_steps = set()
        self.sources: Dict[int, Dict[str, Any]] = {}
        self.total_sources = 0
        self.timeline: List[Dict[str, Any]] = []
        self.pending_calls: Dict[str, Dict[str, Any]] = {}
        self.done: Optional[Dict[str, Any]] = None
        self.error: Optional[str] = None
        self.cancelled = False

    def add_token(self, step: int, text: str):
        self.step_text[step] = self.step_text.get(step, "") + text

    def add_sources(self, sources: List[Dict[str, Any]], total: Optional[int]):
        for i, s in enumerate(sources or []):
            self.sources[s.get("rank", len(self.sources) + i + 1)] = s
        self.total_sources = max(total or 0, len(self.sources), self.total_sources)

    def answer(self) -> str:
        """Text after the last tool step; narration written before tool calls is not the answer."""
        last_tool = max(self.tool_steps) if self.tool_steps else -1
        tail = "".join(t for s, t in sorted(self.step_text.items()) if s > last_tool)
        if tail.strip():
            return tail
        for s in sorted(self.step_text, reverse=True):
            if self.step_text[s].strip():
                return self.step_text[s]
        return ""


async def agent_event_generator(
    query: str,
    provider: str,
    model: Optional[str] = None,
    chat_id: Optional[str] = None,
    persona_id: str = "default",
    temp_file_path: Optional[str] = None,
    temp_file_name: Optional[str] = None,
    use_web_search: bool = False,
):
    """Run the agent for `query`; yield SSE dicts; persist the user and final AI message."""
    t_start = time.time()

    if not chat_id:
        chat_id = str(uuid.uuid4())
        db.create_chat(chat_id, title=query[:50])
        chat_history: List[Dict[str, Any]] = []
    else:
        chat_history = db.get_messages(chat_id)   # read before the current message is stored

    db.add_message(chat_id, "user", query)
    yield _sse("chat_id", {"chat_id": chat_id})

    from bookmind.persona import persona_service
    p_config = persona_service.get_persona(persona_id)
    yield _sse("session_init", {"persona": p_config.get("meta", {})})
    yield _sse("status", {"stage": "agent", "message": "กำลังคิด..."})

    state = _RunState()
    cancel = threading.Event()
    persisted = False

    def persist():
        nonlocal persisted
        if persisted:
            return
        persisted = True
        text = state.answer()
        if not text.strip():
            return
        done = state.done or {}
        meta = {
            "mode": "agent",
            "provider": provider,
            "model": model,
            "steps": done.get("steps"),
            "tool_calls": done.get("tool_calls"),
            "finish": done.get("finish") or ("cancelled" if state.cancelled else "error" if state.error else None),
            "duration": done.get("duration"),
            "usage": done.get("usage"),
            "total_time": round(time.time() - t_start, 2),
            "sources": [state.sources[k] for k in sorted(state.sources)],
            "total_sources": state.total_sources,
            "timeline": state.timeline,
        }
        if state.error:
            meta["error"] = state.error
        db.add_message(chat_id, "ai", text, metadata=meta)

    try:
        stream = chat_service.run_agent_stream(
            query,
            chat_history=chat_history,
            provider=provider,
            model=model,
            persona_id=persona_id,
            use_web_search=use_web_search,
            attachment_path=temp_file_path,
            attachment_name=temp_file_name,
            chat_id=chat_id,
            max_steps=_int_setting("agent_max_steps", 0),
            cancel=cancel,
        )
        async with aclosing(stream) as events:
            async for event in events:
                e_type = event.get("type")
                data = {k: v for k, v in event.items() if k != "type"}

                if e_type == "token":
                    state.add_token(int(event.get("step") or 0), event.get("text", ""))
                elif e_type == "tool_call":
                    state.tool_steps.add(int(event.get("step") or 0))
                    state.pending_calls[event.get("id")] = event
                elif e_type == "tool_result":
                    call = state.pending_calls.pop(event.get("id"), {})
                    state.timeline.append({
                        "step": event.get("step"),
                        "name": event.get("name"),
                        "title": event.get("title"),
                        "arguments": call.get("arguments"),
                        "error": event.get("error"),
                        "duration": event.get("duration"),
                    })
                elif e_type == "sources":
                    state.add_sources(event.get("sources") or [], event.get("total"))
                    data["total"] = state.total_sources
                elif e_type == "error":
                    state.error = event.get("message")
                elif e_type == "cancelled":
                    state.cancelled = True
                elif e_type == "done":
                    state.done = dict(event)
                    data = dict(data)
                    data["total_time"] = round(time.time() - t_start, 2)
                    data["provider"] = provider
                    data["model"] = model
                    data["sources_total"] = state.total_sources
                    persist()
                elif e_type in ("step_start", "reasoning", "retry"):
                    pass
                else:
                    continue   # unknown event types are not forwarded

                yield _sse(e_type, data)

        if state.done is None:
            # Runner ended without `done` (error / cancel): still close the stream for the client.
            persist()
            finish = "cancelled" if state.cancelled else "error"
            yield _sse("done", {
                "finish": finish, "provider": provider, "model": model,
                "total_time": round(time.time() - t_start, 2),
                "steps": None, "tool_calls": len(state.timeline),
            })
    finally:
        cancel.set()
        if state.done is None and not state.error:
            state.cancelled = True
        persist()   # also runs on client disconnect: keeps the partial answer
