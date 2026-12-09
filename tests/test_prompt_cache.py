"""
เทสแคช — prefix ของ request ต้องคงที่ทุกไบต์ระหว่าง step และ provider ที่ต้อง opt-in ต้องได้ marker
(ยกหลักการจาก Aetox: internal/model/{anthropic,openrouter_cache}.go, cognitive/agent.go)
รัน:  .venv/bin/python -m pytest tests/test_prompt_cache.py -q
"""
import os
import sys
import threading

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bookmind.agent.loop import AgentConfig, AgentLoop
from bookmind.agent.runner import HISTORY_KEEP, HISTORY_STEP, cache_key_for, history_to_messages
from bookmind.tools.base import SourceRegistry, Tool, ToolContext, ToolResult
from bookmind.tools.web import PageCache
from bookmind.providers.anthropic_messages.client import AnthropicMessagesClient
from bookmind.providers.openai_chat.client import OpenAIChatClient
from bookmind.providers.openai_responses.client import OpenAIResponsesClient
from bookmind.providers.shared import cache as pc
from bookmind.providers.shared.tool_stream import StepChunk
from bookmind.providers.shared.types import GenerationConfig, Message, ToolCall, ToolSpec

TOOLS = [ToolSpec("a", "first"), ToolSpec("b", "second")]
MSGS = [Message("system", "be helpful"), Message("user", "q1"), Message("assistant", "a1"), Message("user", "q2")]


def _client(cls, base, model="m"):
    return cls(provider_id="p", base_url=base, model_name=model)


# ── Anthropic ──────────────────────────────────
def test_anthropic_native_marks_tools_system_and_last_message():
    body = _client(AnthropicMessagesClient, "https://api.anthropic.com")._body(MSGS, None, True, TOOLS)
    assert body["tools"][-1]["cache_control"] == {"type": "ephemeral"} and "cache_control" not in body["tools"][0]
    assert body["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert body["messages"][-1]["content"][-1]["cache_control"] == {"type": "ephemeral"}
    assert all("cache_control" not in b for m in body["messages"][:-1] for b in m["content"])


def test_anthropic_wire_borrowers_get_no_markers():
    body = _client(AnthropicMessagesClient, "https://api.deepseek.com/anthropic")._body(MSGS, None, True, TOOLS)
    assert body["system"] == "be helpful" and "cache_control" not in str(body)


def test_anthropic_prefix_unchanged_when_conversation_grows():
    c = _client(AnthropicMessagesClient, "https://api.anthropic.com")
    before = c._body(MSGS, None, True, TOOLS)
    after = c._body(MSGS + [Message("assistant", "a2"), Message("user", "q3")], None, True, TOOLS)
    strip = lambda m: {"role": m["role"], "content": [{k: v for k, v in b.items() if k != "cache_control"} for b in m["content"]]}
    assert before["tools"] == after["tools"] and before["system"] == after["system"]
    assert [strip(m) for m in before["messages"]] == [strip(m) for m in after["messages"][: len(before["messages"])]]


def test_anthropic_usage_counts_cache_as_addends():
    u = pc.anthropic_usage({"input_tokens": 43, "cache_read_input_tokens": 3968, "cache_creation_input_tokens": 100, "output_tokens": 7})
    assert u == {"prompt_tokens": 4111, "completion_tokens": 7, "total_tokens": 4118, "cached_tokens": 3968}


# ── OpenAI-compatible ─────────────────────────
def test_openai_gets_prompt_cache_key_only_on_openai_host():
    cfg = GenerationConfig(cache_key="abc")
    assert _client(OpenAIChatClient, "https://api.openai.com/v1")._body(MSGS, cfg, True, TOOLS)["prompt_cache_key"] == "abc"
    assert "prompt_cache_key" not in _client(OpenAIChatClient, "http://localhost:8080/v1")._body(MSGS, cfg, True, TOOLS)
    assert _client(OpenAIResponsesClient, "https://api.openai.com/v1")._body(MSGS, cfg, True, TOOLS)["prompt_cache_key"] == "abc"
    assert "prompt_cache_key" not in _client(OpenAIResponsesClient, "https://example.com/v1")._body(MSGS, cfg, True, TOOLS)


def test_openai_stream_asks_for_usage():
    assert _client(OpenAIChatClient, "http://x/v1")._body(MSGS, None, True)["stream_options"] == {"include_usage": True}
    assert "stream_options" not in _client(OpenAIChatClient, "http://x/v1")._body(MSGS, None, False)


def test_openrouter_claude_gets_breakpoints_and_session_id_others_do_not():
    cfg = GenerationConfig(cache_key="sess")
    body = _client(OpenAIChatClient, "https://openrouter.ai/api/v1", "anthropic/claude-x")._body(MSGS, cfg, True, TOOLS)
    assert body["session_id"] == "sess" and body["tools"][-1]["cache_control"] == {"type": "ephemeral"}
    marked = [m for m in body["messages"] if isinstance(m["content"], list)]
    assert [m["role"] for m in marked] == ["system", "user"] and marked[-1]["content"][0]["text"] == "q2"
    other = _client(OpenAIChatClient, "https://openrouter.ai/api/v1", "qwen/qwen3")._body(MSGS, cfg, True, TOOLS)
    assert other["session_id"] == "sess" and "cache_control" not in str(other)


def test_openai_usage_normalises_every_vendor_shape():
    assert pc.openai_usage({"prompt_tokens": 100, "completion_tokens": 5, "prompt_tokens_details": {"cached_tokens": 80}})["cached_tokens"] == 80
    assert pc.openai_usage({"prompt_tokens": 100, "prompt_cache_hit_tokens": 64})["cached_tokens"] == 64
    assert pc.openai_usage({"input_tokens": 9, "output_tokens": 1, "input_tokens_details": {"cached_tokens": 4}}) == {
        "prompt_tokens": 9, "completion_tokens": 1, "total_tokens": 10, "cached_tokens": 4}
    assert pc.openai_usage(None)["cached_tokens"] == 0


# ── loop: prefix stable between steps ─────────
class Big(Tool):
    name = "big"
    description = "d"
    parameters = {"type": "object", "properties": {"q": {"type": "string"}}}

    def run(self, args, ctx):
        return ToolResult("x" * 3000, title="big")


class Recorder:
    def __init__(self, steps):
        self.steps, self.seen = list(steps), []

    def chat_stream(self, provider, messages, tools, model, config):
        self.seen.append([(m.role, m.content) for m in messages])   # snapshot — list is mutated later
        text, calls = self.steps.pop(0)
        if text:
            yield StepChunk(kind="text", text=text)
        for c in calls:
            yield StepChunk(kind="tool_call", tool_call=c)
        yield StepChunk(kind="finish", finish_reason="tool_calls" if calls else "stop", usage={"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11, "cached_tokens": 6})


def test_loop_request_prefix_is_byte_stable_until_a_batch_prune_and_usage_reports_cache():
    steps = [("", [ToolCall(id=str(i), name="big", arguments={"q": str(i)})]) for i in range(12)] + [("จบ", [])]
    llm = Recorder(steps)
    loop = AgentLoop([Big()], AgentConfig(context_char_budget=15000, keep_recent_tool_results=1, retry_base_delay=0), llm=llm)
    events = list(loop.run([Message("system", "s"), Message("user", "hi")]))
    breaks = 0
    for prev, cur in zip(llm.seen, llm.seen[1:]):
        if cur[: len(prev)] != prev:
            breaks += 1
    assert breaks <= 4, f"prefix changed on {breaks} of {len(llm.seen) - 1} steps — pruning must be batched"
    done = events[-1]
    assert done["type"] == "done" and done["usage"]["cached_tokens"] == 6 * 13


# ── runner: history window + cache key ────────
def _hist(n):
    return [{"role": "user" if i % 2 == 0 else "ai", "content": f"m{i}"} for i in range(n)]


def test_history_window_start_moves_in_steps_not_every_message():
    starts = {n: history_to_messages(_hist(n))[0].content for n in range(1, 60)}
    assert starts[HISTORY_KEEP] == "m0" and starts[HISTORY_KEEP + HISTORY_STEP - 1] == "m0"
    changes = sum(1 for n in range(2, 60) if starts[n] != starts[n - 1])
    assert changes <= 60 // HISTORY_STEP
    assert all(history_to_messages(_hist(n))[0].role == "user" for n in range(1, 60))


def test_cache_key_is_stable_per_chat_opaque_and_random_without_chat():
    assert cache_key_for("chat-1") == cache_key_for("chat-1") != cache_key_for("chat-2")
    assert "chat-1" not in cache_key_for("chat-1")
    assert cache_key_for(None) != cache_key_for(None)


# ── tools ─────────────────────────────────────
def test_source_registry_points_at_passages_already_shown_until_forgotten():
    r = SourceRegistry()
    n = r.add("text", key="k")
    assert r.first_show(n) is True and r.first_show(n) is False
    r.forget_shown()
    assert r.first_show(n) is True


def test_search_books_does_not_resend_a_passage_already_in_the_transcript():
    from bookmind.tools.books import SearchBooksTool

    class S:
        def search_detailed(self, q, top_k=5, titles=None, categories=None, doc_ids=None, **kwargs):
            return [{"id": 1, "text": "passage body", "title": "Book", "score": 0.9}]

    ctx = ToolContext(get_searcher=lambda: S())
    first = SearchBooksTool().run({"query": "a"}, ctx).output
    again = SearchBooksTool().run({"query": "b"}, ctx).output
    assert "passage body" in first and "passage body" not in again and "[1]" in again


def test_page_cache_is_thread_safe_and_evicts_oldest():
    c = PageCache(maxsize=8)

    def work(k):
        for i in range(200):
            c.put(f"{k}-{i}", "t")
            c.get(f"{k}-{i - 3}")

    ts = [threading.Thread(target=work, args=(k,)) for k in range(6)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len(c._d) <= 8


def test_web_fetch_tools_share_one_page_cache_across_questions():
    from bookmind.tools import build_tools

    a = next(t for t in build_tools(use_web_search=True) if t.name == "web_fetch")
    b = next(t for t in build_tools(use_web_search=True) if t.name == "web_fetch")
    assert a._cache is b._cache


def test_query_embeddings_are_cached_per_text():
    import numpy as np
    from bookmind.rag.embedder import SentenceTransformerEmbedder as E

    calls = []
    e = E.__new__(E)
    e._qcache, e._qlock = __import__("collections").OrderedDict(), threading.Lock()
    e._embed_queries_uncached = lambda texts: (calls.append(list(texts)), np.arange(len(texts) * 3, dtype="float32").reshape(len(texts), 3))[1]
    v1 = e.embed_queries(["a", "b"])
    v2 = e.embed_queries(["b", "c", "a"])
    assert calls == [["a", "b"], ["c"]] and v2.shape == (3, 3) and (v2[0] == v1[1]).all() and (v2[2] == v1[0]).all()
