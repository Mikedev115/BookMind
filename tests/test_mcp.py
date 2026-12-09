"""MCP: the protocol, the tools, and both transports — with a fake library, no model.

What is pinned here:
  * a JSON-RPC transcript (initialize → tools/list → tools/call) answers in order over stdio;
  * a tool that fails is `isError` content, not a broken session;
  * the six tools an outside agent sees, and `chunk_id` as the id it keeps between calls;
  * POST /mcp returns the same replies as stdio for the same messages.
Run:  .venv/bin/python -m pytest tests/test_mcp.py -q
"""
import io
import json
import os
import sys

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bookmind.mcp import server, tools as mcp_tools  # noqa: E402

ROW = {"id": 7, "text": "The boat is eleven metres long.", "score": 0.81, "title": "sailing",
       "category": None, "doc_id": 2, "heading": "The boat", "section": 1, "page_from": 3, "page_to": 3}


class FakeSearcher:
    def search_detailed(self, query, top_k=None, titles=None, categories=None, doc_ids=None, **kwargs):
        return [dict(ROW)]

    def list_documents(self):
        return [{"title": "sailing", "category": None, "chunks": 3, "first_id": 2, "doc_id": 2}]

    def outline(self, doc_id=None, title=None):
        return [{"level": 0, "title": "The boat", "page": 3, "section": 1}]

    def section_chunks(self, doc_id=None, title=None, section_id=None, offset=0, limit=6):
        return [dict(ROW)]

    def neighbors(self, chunk_id, before=1, after=1):
        return [dict(ROW)] if chunk_id == 7 else []


def built_tools(ask=None):
    return mcp_tools.build_tools(lambda: FakeSearcher(), ask or (lambda q: "คำตอบจาก BookMind"))


def rpc(method, params=None, mid=1, tools=None):
    return server.handle({"jsonrpc": "2.0", "id": mid, "method": method, "params": params or {}}, tools or built_tools())


def test_stdio_transcript_answers_every_message_in_order():
    lines = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},          # notification: no reply
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
         "params": {"name": "search_books", "arguments": {"query": "how long is the boat"}}},
    ]
    stdin = io.StringIO("\n".join(json.dumps(m, ensure_ascii=False) for m in lines) + "\n")
    stdout = io.StringIO()
    server.serve(built_tools(), stdin=stdin, stdout=stdout)
    replies = [json.loads(line) for line in stdout.getvalue().strip().splitlines()]

    assert [r["id"] for r in replies] == [1, 2, 3]
    assert replies[0]["result"]["serverInfo"]["name"] == "bookmind"
    names = [t["name"] for t in replies[1]["result"]["tools"]]
    assert names == ["search_books", "read_book", "list_books", "book_outline", "read_section", "ask_bookmind"]
    text = replies[2]["result"]["content"][0]["text"]
    assert "chunk 7" in text and "eleven metres" in text and replies[2]["result"]["isError"] is False


def test_a_bad_request_and_an_unknown_tool_are_protocol_errors():
    assert server.handle({"id": 1, "method": "ping"}, built_tools())["error"]["code"] == -32600
    assert rpc("tools/call", {"name": "does_not_exist"}, mid=2)["error"]["code"] == -32602
    assert rpc("nope", mid=3)["error"]["code"] == -32601
    assert rpc("ping", mid=4)["result"] == {}


def test_a_tool_error_is_content_the_caller_can_read():
    reply = rpc("tools/call", {"name": "read_book", "arguments": {"chunk_id": 999}}, mid=5)
    assert reply["result"]["isError"] is True
    assert "ไม่พบ passage" in reply["result"]["content"][0]["text"]

    reply = rpc("tools/call", {"name": "search_books", "arguments": {}}, mid=6)
    assert reply["result"]["isError"] is True and "query" in reply["result"]["content"][0]["text"]


def test_ask_bookmind_uses_the_answer_function_and_reports_its_failure():
    reply = rpc("tools/call", {"name": "ask_bookmind", "arguments": {"question": "how long?"}},
                mid=7, tools=built_tools(lambda q: "ยาว 11 เมตร [1]"))
    assert reply["result"]["content"][0]["text"] == "ยาว 11 เมตร [1]"

    def broken(q):
        raise mcp_tools.ToolError("ผู้ให้บริการ LLM ไม่พร้อม")

    reply = rpc("tools/call", {"name": "ask_bookmind", "arguments": {"question": "x"}}, mid=8,
                tools=built_tools(broken))
    assert reply["result"]["isError"] is True and "LLM" in reply["result"]["content"][0]["text"]


def test_the_schema_offers_the_edition_arguments_and_they_reach_the_searcher():
    seen = {}

    class Recording(FakeSearcher):
        def search_detailed(self, query, top_k=None, titles=None, categories=None, doc_ids=None, **kw):
            seen.update(kw)
            return [dict(ROW)]

    tools = mcp_tools.build_tools(lambda: Recording(), lambda q: "x")
    props = next(t for t in tools if t["name"] == "search_books")["inputSchema"]["properties"]
    assert "year" in props and "include_superseded" in props

    reply = server.handle({"jsonrpc": "2.0", "id": 9, "method": "tools/call",
                           "params": {"name": "search_books",
                                      "arguments": {"query": "boat", "year": 2022,
                                                    "include_superseded": True}}}, tools)
    assert reply["result"]["isError"] is False
    assert seen == {"year": 2022, "include_superseded": True}


def test_a_bad_year_is_a_tool_error_not_a_crash():
    reply = server.handle({"jsonrpc": "2.0", "id": 10, "method": "tools/call",
                           "params": {"name": "search_books",
                                      "arguments": {"query": "boat", "year": "ปีที่แล้ว"}}}, built_tools())
    assert reply["result"]["isError"] is True
    assert "year" in reply["result"]["content"][0]["text"]


def test_post_mcp_answers_the_same_messages(monkeypatch):
    from bookmind.api.routes import external

    monkeypatch.setattr(external, "_MCP_TOOLS", built_tools())
    app = FastAPI()
    app.include_router(external.router)
    client = TestClient(app)

    init = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "initialize",
                                    "params": {"protocolVersion": "2025-03-26"}}).json()
    assert init["result"]["protocolVersion"] == "2025-03-26"

    listing = client.post("/mcp", json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"}).json()
    assert [t["name"] for t in listing["result"]["tools"]][0] == "search_books"

    batch = client.post("/mcp", json=[
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 3, "method": "ping"},
    ]).json()
    assert len(batch) == 1 and batch[0]["id"] == 3

    empty = client.post("/mcp", json=[{"jsonrpc": "2.0", "method": "notifications/initialized"}])
    assert empty.status_code == 204


def test_search_books_never_needs_a_session_only_a_chunk_id():
    """Two independent calls, no shared run: this is what an external agent actually does."""
    tools = built_tools()
    first = server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                           "params": {"name": "search_books", "arguments": {"query": "boat"}}}, tools)
    assert "chunk 7" in first["result"]["content"][0]["text"]

    second = server.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                            "params": {"name": "read_book", "arguments": {"chunk_id": 7}}}, tools)
    assert second["result"]["isError"] is False
    assert "eleven metres" in second["result"]["content"][0]["text"]
