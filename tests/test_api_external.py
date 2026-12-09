"""`/v1` — the surface an external agent uses. No LLM, no models, no Qdrant: a fake searcher.

What this pins:
  * the JSON names an outside caller keeps across calls (`chunk_id`, `doc_id`);
  * searching never reaches the agent (no LLM is configured in these tests at all);
  * a missing index is 503 with a message telling the person what to run;
  * the RemoteSearcher client asks for exactly those paths and reads those shapes.
Run:  .venv/bin/python -m pytest tests/test_api_external.py -q
"""
import os
import sys

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bookmind.api.routes import external  # noqa: E402

HIT = {"id": 7, "text": "The boat is eleven metres long.", "score": 0.81, "title": "sailing",
       "category": None, "doc_id": 2, "heading": None, "section": 1, "page_from": 3, "page_to": 3}


class FakeSearcher:
    def __init__(self):
        self.calls = []

    def search_detailed(self, query, top_k=None, titles=None, categories=None, doc_ids=None, **kwargs):
        self.calls.append(("search", query, top_k, titles, categories, doc_ids))
        return [dict(HIT)]

    def list_documents(self):
        return [{"title": "sailing", "category": None, "chunks": 3, "first_id": 2, "doc_id": 2}]

    def outline(self, doc_id=None, title=None):
        return [{"level": 0, "title": "The boat", "page": 3, "section": 1}]

    def section_chunks(self, doc_id=None, title=None, section_id=None, offset=0, limit=6):
        return [dict(HIT)]

    def neighbors(self, chunk_id, before=1, after=1):
        return [dict(HIT)] if chunk_id == 7 else []

    def get_chunk(self, chunk_id):
        return dict(HIT) if chunk_id == 7 else None


@pytest.fixture
def client(monkeypatch):
    from bookmind.api.chat_service import chat_service

    fake = FakeSearcher()
    monkeypatch.setattr(chat_service, "get_searcher", lambda: fake)
    app = FastAPI()
    app.include_router(external.router)
    return TestClient(app), fake


def test_search_returns_passages_and_never_runs_the_agent(client):
    http, fake = client
    r = http.post("/v1/search", json={"query": "how long is the boat", "k": 2})
    assert r.status_code == 200
    body = r.json()
    assert body["hits"][0]["chunk_id"] == HIT["id"] and body["hits"][0]["doc_id"] == 2
    assert body["hits"][0]["text"] == HIT["text"]
    assert "took_ms" in body
    assert fake.calls == [("search", "how long is the boat", 2, None, None, None)]


def test_empty_query_is_a_400_with_a_readable_message(client):
    http, _ = client
    r = http.post("/v1/search", json={"query": "  "})
    assert r.status_code == 400 and "query" in r.json()["detail"]


def test_books_and_outline_and_chunks_keep_the_same_names(client):
    http, _ = client
    assert http.get("/v1/books").json()["books"][0]["doc_id"] == 2
    assert http.get("/v1/outline", params={"title": "sailing"}).json()["entries"][0]["section"] == 1
    chunks = http.get("/v1/chunks/7", params={"before": 0, "after": 0}).json()["chunks"]
    assert chunks[0]["chunk_id"] == 7 or chunks[0]["id"] == 7
    assert http.get("/v1/chunks/999").status_code == 404
    assert http.get("/v1/section", params={"title": "sailing", "section": 1}).json()["chunks"][0]["chunk_id"] == 7


def test_no_index_is_503_and_says_what_to_run(monkeypatch):
    from bookmind.api.chat_service import chat_service

    def missing():
        raise FileNotFoundError("no index")

    monkeypatch.setattr(chat_service, "get_searcher", missing)
    app = FastAPI()
    app.include_router(external.router)
    r = TestClient(app).post("/v1/search", json={"query": "anything"})
    assert r.status_code == 503 and "bookmind index" in r.json()["detail"]


def test_the_edition_fields_reach_an_outside_caller():
    """A caller keeps `year`/`edition_status`/`edition_label` and gets the warning when only an old edition exists."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from bookmind.api.routes import external

    class OldEdition:
        def search_detailed(self, query, top_k=None, titles=None, categories=None, doc_ids=None, **kw):
            assert kw == {"year": 2022, "include_superseded": True, "include_expired": False}
            return [{**HIT, "year": 2022, "edition_status": "superseded",
                     "edition_label": "ฉบับปี 2565 (ถูกแทนที่แล้ว)"}]

        def list_documents(self):
            return [{"title": "คู่มือ", "category": None, "chunks": 2, "first_id": 0, "doc_id": 2,
                     "year": 2022, "edition_status": "superseded"}]

    from bookmind.api.chat_service import chat_service
    original = chat_service.get_searcher
    chat_service.get_searcher = lambda: OldEdition()
    try:
        app = FastAPI()
        app.include_router(external.router)
        http = TestClient(app)
        body = http.post("/v1/search", json={"query": "ข้อกำหนด", "year": 2022,
                                            "include_superseded": True}).json()
        assert body["hits"][0]["year"] == 2022
        assert body["hits"][0]["edition_label"] == "ฉบับปี 2565 (ถูกแทนที่แล้ว)"
        assert body["warning"] and "ถูกแทนที่" in body["warning"]

        books = http.get("/v1/books").json()["books"]
        assert books[0]["year"] == 2022 and books[0]["edition_status"] == "superseded"
        assert books[0]["edition_label"] == "ฉบับปี 2565 (ถูกแทนที่แล้ว)"
    finally:
        chat_service.get_searcher = original


def test_remote_searcher_asks_for_the_same_paths_and_reads_the_same_shapes(monkeypatch):
    """The client lives in another process: it can only be right if the names match the server."""
    from bookmind.rag.remote import RemoteSearcher

    seen = []
    searcher = RemoteSearcher("http://127.0.0.1:9999")

    def fake_open(target, timeout=None):
        req = target if hasattr(target, "full_url") else None
        url = req.full_url if req else target
        seen.append(url)
        body = None
        if req is not None and req.data:
            import json as _json

            body = _json.loads(req.data.decode())
            seen.append(body)
        if "/v1/search" in url:
            return {"hits": [dict(HIT)], "took_ms": 1}
        if "/v1/books" in url:
            return {"books": [{"title": "sailing", "doc_id": 2, "chunks": 3}]}
        if "/v1/outline" in url:
            return {"entries": [{"title": "The boat", "section": 1, "page": 3, "level": 0}]}
        if "/v1/chunks/" in url:
            return {"chunks": [dict(HIT)]}
        if "/v1/section" in url:
            return {"chunks": [dict(HIT)]}
        if "/health" in url:
            return {"ok": True, "index": True}
        raise AssertionError(url)

    monkeypatch.setattr(searcher, "_open", fake_open)
    hits = searcher.search_detailed("how long", top_k=2)
    assert hits[0]["id"] == 7
    assert any("/v1/search" in u for u in seen)
    assert {"query": "how long", "k": 2} in seen
    assert searcher.list_documents()[0]["doc_id"] == 2
    assert searcher.outline(title="sailing")[0]["section"] == 1
    assert searcher.neighbors(7)[0]["text"] == HIT["text"]
    assert searcher.get_chunk(7)["id"] == 7
