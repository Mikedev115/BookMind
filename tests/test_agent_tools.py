"""
เทส tools ของ agent: คลังหนังสือ (searcher ปลอม), web_search (gate/fan-out/domain), web_fetch (SSRF/cache/find/window)
และ runner. ไม่ใช้เครือข่ายจริงและไม่ใช้โมเดลจริง
"""
import http.server
import os
import sys
import threading

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bookmind.tools.base import SourceRegistry, ToolContext
from bookmind.tools.books import ListBooksTool, ReadBookTool, SearchBooksTool
from bookmind.tools import web as webmod
from bookmind.tools.web import (
    PageCache, SearchGate, SearchOutcome, UnsafeURL, WebFetchTool, WebSearchTool,
    check_url_safe, filter_by_domain, find_in_text, merge_results,
)


# ── books ──────────────────────────────────────
class FakeSearcher:
    def __init__(self):
        self.docs = [
            {"id": 0, "text": "[Atomic Habits] นิสัยเล็ก ๆ", "score": 0.9, "title": "Atomic Habits"},
            {"id": 1, "text": "[Atomic Habits] กฎข้อที่สอง", "score": 0.5, "title": "Atomic Habits"},
            {"id": 2, "text": "[Atomic Habits] กฎข้อที่สาม", "score": 0.4, "title": "Atomic Habits"},
        ]

    def search_detailed(self, query, top_k=None, titles=None, categories=None, doc_ids=None, **kwargs):
        self.last_filter = {"titles": titles, "categories": categories}
        if titles and not any(t in "Atomic Habits" for t in titles):
            return []
        if categories and "self-help" not in categories:
            return []
        return self.docs[:1] if "นิสัย" in query else []

    def neighbors(self, chunk_id, before=1, after=1):
        return [d for d in self.docs if chunk_id - before <= d["id"] <= chunk_id + after]

    def list_documents(self):
        return [{"title": "Atomic Habits", "category": "self-help", "chunks": 3, "first_id": 0},
                {"title": "Deep Work", "category": "productivity", "chunks": 2, "first_id": 3}]


def books_ctx(searcher=None):
    return ToolContext(get_searcher=lambda: searcher or FakeSearcher())


def test_search_books_passes_the_edition_arguments_and_shows_the_label():
    """An agent must be able to ask for a year, and the source line must say which edition it is."""
    class Editioned(FakeSearcher):
        def __init__(self):
            self.docs = [{"id": 4, "text": "[คู่มือ] ข้อกำหนดปีเก่า", "score": 0.8, "title": "คู่มือ",
                          "year": 2022, "edition_status": "superseded",
                          "edition_label": "ฉบับปี 2565 (ถูกแทนที่แล้ว)"}]
            self.seen = {}

        def search_detailed(self, query, top_k=None, titles=None, categories=None, doc_ids=None, **kw):
            self.seen = kw
            return self.docs

    searcher = Editioned()
    res = SearchBooksTool().run({"query": "ข้อกำหนด", "year": 2022, "include_superseded": True},
                                books_ctx(searcher))
    assert searcher.seen == {"year": 2022, "include_superseded": True}
    assert "ฉบับปี 2565" in res.output
    assert res.output.startswith("⚠ พบเฉพาะฉบับที่ถูกแทนที่แล้ว")       # the warning leads, not hides


def test_search_books_rejects_a_year_that_is_not_a_number():
    res = SearchBooksTool().run({"query": "นิสัย", "year": "ปีที่แล้ว"}, books_ctx())
    assert res.error and "year" in res.output


def test_list_books_says_the_edition_of_each_document():
    class Editioned(FakeSearcher):
        def list_documents(self):
            return [{"title": "คู่มือ", "category": None, "chunks": 2, "first_id": 0, "year": 2022,
                     "edition_status": "superseded"},
                    {"title": "บันทึก", "category": None, "chunks": 1, "first_id": 2}]

    res = ListBooksTool().run({}, books_ctx(Editioned()))
    assert "ฉบับปี 2565 (ถูกแทนที่แล้ว)" in res.output
    assert "ไม่ระบุปี" in res.output


def test_search_books_numbers_passages_and_registers_sources():
    ctx = books_ctx()
    res = SearchBooksTool().run({"query": "นิสัย"}, ctx)
    assert not res.error and res.output.startswith("[1] Atomic Habits")
    assert "chunk_id=0" in res.output                      # id ถาวรที่ read_book ใช้ได้โดยไม่ต้องพึ่ง [n]
    assert ctx.sources.get(1)["extra"]["chunk_id"] == 0


def test_search_books_no_hits_says_so_without_marking_error():
    res = SearchBooksTool().run({"query": "ไม่มีอะไร"}, books_ctx())
    assert not res.error and "No passages found" in res.output


def test_search_books_without_index_tells_model_not_to_invent():
    def boom():
        raise FileNotFoundError()
    res = SearchBooksTool().run({"query": "x"}, ToolContext(get_searcher=boom))
    assert res.error and "no index" in res.output.lower()


def test_read_book_reads_neighbours_by_chunk_id_and_keeps_numbering_stable():
    ctx = books_ctx()
    SearchBooksTool().run({"query": "นิสัย"}, ctx)
    res = ReadBookTool().run({"chunk_id": 0, "before": 0, "after": 2}, ctx)
    assert not res.error
    assert "[1] · chunk_id=0  <- passage you asked about" in res.output
    assert "[2]" in res.output and "[3]" in res.output
    again = ReadBookTool().run({"chunk_id": 0, "before": 0, "after": 2}, ctx)
    assert "same passage as above, not repeated" in again.output


def test_read_book_works_without_run_state_by_chunk_id():
    ctx = books_ctx()                                       # sources ว่าง: ไม่มี run ให้พึ่งเลย
    res = ReadBookTool().run({"chunk_id": 1, "before": 1, "after": 1}, ctx)
    assert not res.error and "[2] · chunk_id=1  <- passage you asked about" in res.output
    assert len(ctx.sources) == 3


def test_read_book_still_accepts_the_source_alias():
    ctx = books_ctx()
    SearchBooksTool().run({"query": "นิสัย"}, ctx)
    res = ReadBookTool().run({"source": 1}, ctx)
    assert not res.error and "<- passage you asked about" in res.output


def test_read_book_rejects_non_library_numbers():
    ctx = books_ctx()
    ctx.sources.add("web page", url="http://x", kind="web")
    assert ReadBookTool().run({"source": 1}, ctx).error
    assert ReadBookTool().run({"source": 99}, ctx).error
    assert ReadBookTool().run({}, ctx).error                 # ไม่ส่งทั้ง chunk_id และ source
    assert ReadBookTool().run({"chunk_id": 99}, ctx).error   # chunk_id ที่ไม่มีในคลัง


def test_list_books_filters_by_title():
    ctx = books_ctx()
    assert "Atomic Habits" in ListBooksTool().run({}, ctx).output
    assert "No matching" in ListBooksTool().run({"filter": "zzz"}, ctx).output


def test_source_registry_dedupes_by_key_and_hides_extra_from_ui():
    s = SourceRegistry()
    a = s.add("t", key="k", extra={"chunk_id": 1})
    b = s.add("t2", key="k")
    assert a == b == 1 and "extra" not in s.as_list()[0]


# ── web_search ─────────────────────────────────
def result(url, title="t", body="b"):
    return {"title": title, "href": url, "body": body}


class FastGate(SearchGate):
    def __init__(self, **kw):
        super().__init__(sleep=lambda s: None, **kw)


def test_domain_filter_uses_suffix_boundary():
    rs = [result("https://pkg.go.dev/x"), result("https://notgo.dev/y"), result("https://go.dev/z")]
    kept = filter_by_domain(rs, ["go.dev"], [])
    assert [r["href"] for r in kept] == ["https://pkg.go.dev/x", "https://go.dev/z"]
    assert [r["href"] for r in filter_by_domain(rs, [], ["notgo.dev"])] == ["https://pkg.go.dev/x", "https://go.dev/z"]


def test_merge_puts_pages_found_by_both_wordings_first_and_dedupes():
    merged = merge_results([[result("a"), result("b")], [result("c"), result("b")]])
    assert [r["href"] for r in merged][0] == "b" and len(merged) == 3


def test_web_search_fans_out_two_wordings_and_registers_sources():
    seen = []

    def fake(q):
        seen.append(q)
        return SearchOutcome([result(f"https://e.com/{q}")], "ok")

    tool = WebSearchTool(gate=FastGate(), searcher=fake)
    ctx = ToolContext()
    res = tool.run({"query": "one", "queries": ["two", "three"]}, ctx)
    assert sorted(seen) == ["one", "two"]                       # เพดาน 2 คำค้น
    assert not res.error and "[1]" in res.output and len(ctx.sources) == 2


def test_web_search_blocked_starts_cooldown_and_tells_model_not_to_retry():
    gate = FastGate()
    tool = WebSearchTool(gate=gate, searcher=lambda q: SearchOutcome([], "blocked"))
    first = tool.run({"query": "x"}, ToolContext())
    assert first.error and "do not retry" in first.output
    calls = []
    tool._search = lambda q: calls.append(q) or SearchOutcome([result("u")], "ok")
    second = tool.run({"query": "y"}, ToolContext())
    assert second.error and calls == []                          # cooldown: ไม่ยิงเครื่องมือค้นเลย


def test_web_search_network_failure_is_flagged_for_the_net_down_guard():
    res = WebSearchTool(gate=FastGate(), searcher=lambda q: SearchOutcome([], "network")).run({"query": "x"}, ToolContext())
    assert res.error and res.net_error


def test_web_search_empty_is_not_an_error_and_distinct_from_blocked():
    res = WebSearchTool(gate=FastGate(), searcher=lambda q: SearchOutcome([], "empty")).run({"query": "x"}, ToolContext())
    assert not res.error and "no results" in res.output


def test_web_search_requires_a_query():
    assert WebSearchTool().validate({}) is not None and WebSearchTool().validate({"queries": ["a"]}) is None


def test_search_gate_burst_then_paced_and_cooldown():
    t = [0.0]
    slept = []
    gate = SearchGate(burst=2, refill=3.0, cooldown=300, clock=lambda: t[0], sleep=lambda s: (slept.append(s), t.__setitem__(0, t[0] + s)))
    assert gate.wait() is None and gate.wait() is None and slept == []   # burst ออกพร้อมกัน
    assert gate.wait() is None and slept                                 # ตัวที่ 3 ต้องรอ
    gate.block()
    assert gate.wait() and 0 < gate.blocked_for() <= 300


def test_ddgs_classification_of_exceptions():
    assert webmod._classify(RuntimeError("429 Too Many Requests")) == "blocked"
    assert webmod._classify(RuntimeError("No results found.")) == "empty"
    assert webmod._classify(TimeoutError("timed out")) == "network"


# ── web_fetch ──────────────────────────────────
@pytest.mark.parametrize("url", [
    "http://127.0.0.1:8080/x", "http://localhost/x", "http://169.254.169.254/latest",
    "http://192.168.1.1/", "ftp://example.com/x", "http://user:pw@example.com/", "file:///etc/passwd",
])
def test_ssrf_guard_blocks_internal_and_non_http_urls(url):
    with pytest.raises(UnsafeURL):
        check_url_safe(url)


def test_web_fetch_windows_find_and_cache():
    page = "<html><body><article>" + "".join(f"<p>paragraph {i} " + "word " * 30 + "</p>" for i in range(400)) + "<p>NEEDLE-XYZ here</p></article></body></html>"
    fetched = []

    def fetcher(url):
        fetched.append(url)
        return "text/html", page

    tool = WebFetchTool(cache=PageCache(), fetcher=fetcher)
    ctx = ToolContext()
    first = tool.run({"url": "https://e.com/a"}, ctx)
    assert not first.error and "More follows" in first.output and "offset=8000" in first.output
    second = tool.run({"url": "https://e.com/a", "offset": 8000}, ctx)
    assert "characters 8000-" in second.output
    found = tool.run({"url": "https://e.com/a", "find": "needle-xyz"}, ctx)
    assert "1 match" in found.output and "NEEDLE-XYZ" in found.output
    assert len(fetched) == 1                                    # อ่านซ้ำใช้ cache


def test_web_fetch_errors_are_english_and_network_errors_flagged():
    import httpx

    def refused(url):
        raise httpx.ConnectError("refused")

    res = WebFetchTool(fetcher=refused).run({"url": "https://e.com"}, ToolContext())
    assert res.error and res.net_error and "Could not reach" in res.output
    blocked = WebFetchTool().run({"url": "http://127.0.0.1/"}, ToolContext())
    assert blocked.error and not blocked.net_error and "Cannot open" in blocked.output


def test_web_fetch_end_to_end_against_local_server_is_refused_by_ssrf_guard():
    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200); self.send_header("Content-Type", "text/html"); self.end_headers()
            self.wfile.write(b"<html><body>secret</body></html>")
        def log_message(self, *a): pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        res = WebFetchTool().run({"url": f"http://127.0.0.1:{srv.server_port}/"}, ToolContext())
        assert res.error and "private network" in res.output
    finally:
        srv.shutdown()


def test_page_cache_expires_and_evicts():
    t = [0.0]
    c = PageCache(ttl=10, maxsize=2, clock=lambda: t[0])
    c.put("a", "1"); c.put("b", "2"); c.put("c", "3")
    assert c.get("a") is None and c.get("c") == "3"
    t[0] = 11
    assert c.get("c") is None


def test_find_in_text_is_case_insensitive_and_bounded():
    assert find_in_text("Abc abc ABC", "abc") == [0, 4, 8]
    assert len(find_in_text("a" * 100, "a")) == webmod.FIND_MAX_MATCHES


# ── runner ─────────────────────────────────────
def test_runner_builds_transcript_with_history_without_old_citations_and_runs_loop(monkeypatch):
    from bookmind.agent import runner
    from bookmind.providers.shared.tool_stream import StepChunk

    captured = {}

    class LLM:
        def chat_stream(self, provider, messages, tools, model_name, config):
            captured.update(provider=provider, messages=list(messages), tools=[t.name for t in tools], model=model_name)
            yield StepChunk(kind="text", text="สวัสดี")
            yield StepChunk(kind="finish", finish_reason="stop")

    monkeypatch.setattr(runner, "_setting", lambda name, default: default)
    events = list(runner.run_agent(
        "ถามใหม่", chat_history=[{"role": "user", "content": "q1"}, {"role": "ai", "content": "ตอบ [1][2] เก่า"}],
        provider="myprov", model="m1", use_web_search=True, llm=LLM(), get_searcher=lambda: FakeSearcher(),
    ))
    assert events[-1]["type"] == "done"
    assert captured["provider"] == "myprov" and captured["model"] == "m1"
    assert {"search_books", "read_book", "list_books", "web_search", "web_fetch"} <= set(captured["tools"])
    msgs = captured["messages"]
    assert msgs[0].role == "system" and msgs[-1].content == "ถามใหม่"
    assert msgs[2].role == "assistant" and "[1]" not in msgs[2].content
    assert "Reply in the language the user wrote in" in msgs[0].content


# ── filters + outline / section tools ──────────
class StructuredSearcher(FakeSearcher):
    def __init__(self):
        super().__init__()
        self.calls = []

    def outline(self, doc_id=None, title=None):
        return [{"level": 1, "title": "บทที่ 1 นิสัย", "page": 3, "section": 1},
                {"level": 1, "title": "บทที่ 2 ระบบ", "page": 21, "section": 4}]

    def section_chunks(self, doc_id=None, title=None, section_id=None, offset=0, limit=6):
        rows = [{"id": 100 + i, "text": f"ตอนที่ {section_id} passage {i}", "title": "Atomic Habits",
                 "heading": "บทที่ 1 นิสัย", "section": section_id, "score": 0.5} for i in range(8)]
        return rows[offset:offset + limit]


def test_search_books_passes_the_document_filter_and_category():
    from bookmind.tools.books import SearchBooksTool as Tool_

    searcher = StructuredSearcher()
    ctx = books_ctx(searcher)
    res = Tool_().run({"query": "นิสัย", "doc": "atomic", "category": "self-help"}, ctx)
    assert not res.error
    assert searcher.last_filter == {"titles": ["Atomic Habits"], "categories": ["self-help"]}


def test_search_books_names_known_titles_when_the_filter_matches_nothing():
    from bookmind.tools.books import SearchBooksTool as Tool_

    res = Tool_().run({"query": "นิสัย", "doc": "quantum physics"}, books_ctx())
    assert res.error and "Atomic Habits" in res.output


def test_book_outline_lists_sections():
    from bookmind.tools.books import BookOutlineTool

    res = BookOutlineTool().run({"doc": "atomic"}, books_ctx(StructuredSearcher()))
    assert not res.error
    assert "บทที่ 1 นิสัย" in res.output and "[section=1]" in res.output
    assert "(page 21)" in res.output


def test_book_outline_without_an_outline_says_what_to_do():
    from bookmind.tools.books import BookOutlineTool

    class NoToc(StructuredSearcher):
        def outline(self, doc_id=None, title=None):
            return []

    res = BookOutlineTool().run({"doc": "atomic"}, books_ctx(NoToc()))
    assert not res.error and "search_books" in res.output


def test_read_section_pages_through_a_section_and_numbers_passages():
    from bookmind.tools.books import ReadSectionTool

    ctx = books_ctx(StructuredSearcher())
    first = ReadSectionTool().run({"doc": "atomic", "section": 1}, ctx)
    assert "part=2" in first.output and first.output.count("[") >= 6
    second = ReadSectionTool().run({"doc": "atomic", "section": 1, "part": 2}, ctx)
    assert "passage 6" in second.output and "part=3" not in second.output


def test_read_section_pages_show_stable_chunk_ids():
    from bookmind.tools.books import ReadSectionTool

    res = ReadSectionTool().run({"doc": "atomic", "section": 1}, books_ctx(StructuredSearcher()))
    assert "chunk_id=100" in res.output and "chunk_id=105" in res.output


def test_book_outline_shows_chunk_id_when_the_outline_carries_one():
    from bookmind.tools.books import BookOutlineTool

    class WithIds(StructuredSearcher):
        def outline(self, doc_id=None, title=None):
            return [{"level": 1, "title": "บทที่ 1", "page": 3, "section": 1, "id": 55}]

    res = BookOutlineTool().run({"doc": "atomic"}, books_ctx(WithIds()))
    assert "[section=1]" in res.output and "chunk_id=55" in res.output


def test_read_section_rejects_a_bad_section():
    from bookmind.tools.books import ReadSectionTool

    res = ReadSectionTool().run({"doc": "atomic", "section": "abc"}, books_ctx())
    assert res.error and "integer" in res.output
