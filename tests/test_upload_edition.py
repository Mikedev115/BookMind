"""The upload endpoint with an edition year: it registers the year at once, and the index/duplicate
verdict arrives on the document row after the background ingest.

Run:  .venv/bin/python -m pytest tests/test_upload_edition.py -q
"""
import asyncio
import os
import sys

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bookmind import config
import bookmind.platform.db as database
from bookmind.platform import library
from bookmind.rag import registry

registry._ensure_builtins()
from test_retrieval_index import DOC_A  # noqa: E402,F401  (registers fakes)

from bookmind.api.routes import admin  # noqa: E402


@pytest.fixture
def app(tmp_path, monkeypatch):
    settings = {"embedding_model": "fake-embed-a", "reranker_model": "fake-rerank",
                "keyword_tokenizer": "char-ngram", "relevance_threshold": "0.0"}
    monkeypatch.setattr(config, "_db_raw", lambda k: settings.get(k))
    monkeypatch.setattr(config, "DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(config, "STORAGE_DIR", str(tmp_path / "storage"))
    monkeypatch.setattr(database, "DB_PATH", str(tmp_path / "t.db"))
    os.makedirs(os.path.join(config.DATA_DIR, "uploads"), exist_ok=True)
    os.makedirs(config.STORAGE_DIR, exist_ok=True)
    database.db = database.Database()
    import bookmind.platform.db as module_db

    monkeypatch.setattr(module_db, "db", database.db)
    import bookmind.ingest.ingestor as ingestor_module
    import bookmind.api.routes.admin as admin_module

    monkeypatch.setattr(ingestor_module, "db", database.db)
    monkeypatch.setattr(admin_module, "db", database.db)

    class QuietIngestor:
        async def process_document(self, *a, **k):
            return None

    monkeypatch.setattr(admin_module, "get_ingestor", lambda: QuietIngestor())
    application = FastAPI()
    application.include_router(admin.router)
    return TestClient(application)


def test_upload_takes_a_year_and_answers_with_it(app):
    body = "# Fruit\n\n" + "\n".join(DOC_A)
    r = app.post("/api/upload", files={"file": ("คู่มือทดสอบ 2565.md", body.encode(), "text/markdown")},
                 data={"book_title": "คู่มือทดสอบ", "year": "2565"})
    assert r.status_code == 200
    payload = r.json()
    assert payload["status"] == "pending" and payload["edition_year"] == 2022
    assert payload["family"]

    row = database.db.get_document(payload["doc_id"])
    assert row["edition_year"] == 2022 and row["book_title"] == "คู่มือทดสอบ"


def test_the_documents_list_carries_the_edition_fields(app):
    body = "# Fruit\n\n" + "\n".join(DOC_A)
    doc_id = app.post("/api/upload", files={"file": ("x.md", body.encode(), "text/markdown")},
                      data={"year": "2024"}).json()["doc_id"]
    database.db.update_edition(doc_id, edition_status="current")
    documents = app.get("/api/documents").json()["documents"]
    row = next(d for d in documents if d["id"] == doc_id)
    assert row["edition_year"] == 2024
    assert row["edition_status"] == "current"
    assert row["edition_label"] == "ฉบับปี 2567"


def test_a_year_that_cannot_be_read_is_left_unknown_instead_of_guessed(app):
    body = "# Fruit\n\n" + "\n".join(DOC_A)
    payload = app.post("/api/upload", files={"file": ("y.md", body.encode(), "text/markdown")},
                       data={"year": "ไม่ทราบปี"}).json()
    assert payload["edition_year"] is None
