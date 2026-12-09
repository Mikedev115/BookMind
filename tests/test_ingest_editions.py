"""Ingest rules for editions: a copy is refused, a newer year supersedes the older one, and a
document with no year stays unknown instead of being guessed.

Real files on a temp library, fake embedder, no Qdrant server.
Run:  .venv/bin/python -m pytest tests/test_ingest_editions.py -q
"""
import asyncio
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bookmind import config
import bookmind.platform.db as database
from bookmind.platform import library
from bookmind.rag import registry

registry._ensure_builtins()
from test_retrieval_index import DOC_A, DOC_B  # noqa: E402,F401  (registers fake embedder/reranker)

from bookmind.ingest.ingestor import Ingestor  # noqa: E402
from bookmind.platform.db import db  # noqa: E402
from bookmind.rag.index_meta import IndexPaths, read_meta  # noqa: E402


@pytest.fixture
def lib(tmp_path, monkeypatch):
    settings = {"embedding_model": "fake-embed-a", "reranker_model": "fake-rerank",
                "keyword_tokenizer": "char-ngram", "relevance_threshold": "0.0"}
    monkeypatch.setattr(config, "_db_raw", lambda k: settings.get(k))
    for var in ("EMBEDDING_MODEL", "RERANKER_MODEL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(config, "DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(config, "STORAGE_DIR", str(tmp_path / "storage"))
    monkeypatch.setattr(config, "RERANK_SCORE_GAP", 10.0, raising=False)
    monkeypatch.setattr(database, "DB_PATH", str(tmp_path / "t.db"))
    os.makedirs(os.path.join(config.DATA_DIR, "uploads"), exist_ok=True)
    os.makedirs(config.STORAGE_DIR, exist_ok=True)
    database.db = database.Database()
    import bookmind.platform.db as module_db

    monkeypatch.setattr(module_db, "db", database.db)
    import bookmind.ingest.ingestor as ingestor_module

    monkeypatch.setattr(ingestor_module, "db", database.db)
    return tmp_path


def put(lib, name, body):
    path = os.path.join(library.upload_dir(), name)
    with open(path, "w", encoding="utf-8") as f:
        f.write(body)
    return path


def ingest(lib, path, title=None, year=None):
    doc_id = database.db.add_document(filename=os.path.basename(path), book_title=title,
                                      edition_year=year)
    asyncio.run(Ingestor().process_document(doc_id, path, book_title=title))
    return doc_id, database.db.get_document(doc_id)


def chunks_now(lib):
    meta = read_meta(IndexPaths(config.STORAGE_DIR, config.INDEX_NAME)) or {}
    return int(meta.get("chunks") or 0)


def test_a_copy_of_the_same_text_is_refused(lib):
    body = "# Fruit\n\n" + "\n".join(DOC_A)
    first, row1 = ingest(lib, put(lib, "fruit.md", body), title="Fruit Book")
    assert row1["status"] == "COMPLETED" and row1["content_hash"]
    indexed = chunks_now(lib)

    second, row2 = ingest(lib, put(lib, "fruit-copy.md", body), title="Fruit Book (copy)")
    assert row2["status"] == "DUPLICATE"
    assert f"#{first}" in row2["error_message"]
    assert row2["edition_status"] == "duplicate"
    assert chunks_now(lib) == indexed          # nothing new was embedded


def test_a_newer_year_supersedes_the_older_one_without_deleting_it(lib):
    old, row_old = ingest(lib, put(lib, "คู่มือทดสอบ 2565.md", "# Fruit\n\n" + "\n".join(DOC_A)),
                          title="คู่มือทดสอบ 2565")
    assert row_old["edition_year"] == 2022 and row_old["edition_status"] == "current"

    new, row_new = ingest(lib, put(lib, "คู่มือทดสอบ 2567.md", "# Rust\n\n" + "\n".join(DOC_B)),
                          title="คู่มือทดสอบ 2567")
    assert row_new["edition_year"] == 2024 and row_new["edition_status"] == "current"
    assert row_new["supersedes"] == old
    assert row_new["family"] == row_old["family"]

    old_after = database.db.get_document(old)
    assert old_after["edition_status"] == "superseded"
    assert database.db.get_document(old) is not None          # marked, never deleted


def test_the_index_carries_the_edition_into_every_point(lib):
    from bookmind.rag.stores.qdrant import QdrantStore

    doc_id, row = ingest(lib, put(lib, "คู่มือทดสอบ 2567.md", "# Fruit\n\n" + "\n".join(DOC_A)),
                         title="คู่มือทดสอบ 2567")
    store = QdrantStore(IndexPaths(config.STORAGE_DIR, config.INDEX_NAME))
    point = store.client.retrieve(store.collection, ids=[0], with_payload=True, with_vectors=False)[0]
    assert point.payload["year"] == 2024
    assert point.payload["edition_status"] == "current"
    assert point.payload["family"] == row["family"] and point.payload["family"]


def test_a_document_without_a_year_stays_unknown_and_supersedes_nothing(lib):
    first, _ = ingest(lib, put(lib, "notes-a.md", "# A\n\n" + "\n".join(DOC_A)), title="บันทึก")
    second, row = ingest(lib, put(lib, "notes-b.md", "# B\n\n" + "\n".join(DOC_B)), title="บันทึก")
    assert row["edition_year"] is None and row["edition_status"] == "unknown"
    assert row["supersedes"] is None
    assert database.db.get_document(first)["edition_status"] == "unknown"


# ── the search policy (step 6) ────────────────────────────────────────────────
MARKER = "shared marker alpha"


def _two_editions(lib):
    from bookmind.rag.service import RAGSearcher

    ingest(lib, put(lib, "คู่มือทดสอบ 2565.md", "# Fruit\n\n" + "\n".join(DOC_A) + f"\n\n{MARKER}"),
           title="คู่มือทดสอบ 2565")
    ingest(lib, put(lib, "คู่มือทดสอบ 2567.md", "# Rust\n\n" + "\n".join(DOC_B) + f"\n\n{MARKER}"),
           title="คู่มือทดสอบ 2567")
    searcher = RAGSearcher()
    searcher.load_index()
    return searcher


def test_search_gives_one_edition_and_the_old_year_is_opt_in(lib):
    searcher = _two_editions(lib)
    hits = searcher.search_detailed(MARKER, top_k=10)
    assert hits, "the marker is in both editions"
    assert {h["year"] for h in hits} == {2024}
    assert {h["edition_status"] for h in hits} == {"current"}
    assert all(h["edition_label"] == "ฉบับปี 2567" for h in hits)

    old = searcher.search_detailed(MARKER, top_k=10, year=2022)
    assert old and {h["year"] for h in old} == {2022}
    assert {h["edition_status"] for h in old} == {"superseded"}


def test_an_expired_document_is_dropped_when_something_current_matches(lib):
    current, _ = ingest(lib, put(lib, "คู่มือปัจจุบัน.md", "# Now\n\n" + "\n".join(DOC_A) + f"\n\n{MARKER}"),
                        title="คู่มือปัจจุบัน")
    expired_path = put(lib, "ประกาศเก่า.md", "# Old\n\n" + "\n".join(DOC_B) + f"\n\n{MARKER}")
    expired_id = database.db.add_document(filename=os.path.basename(expired_path),
                                          book_title="ประกาศเก่า", valid_to="2020-01-01")
    asyncio.run(Ingestor().process_document(expired_id, expired_path, book_title="ประกาศเก่า"))
    assert database.db.get_document(expired_id)["valid_to"] == "2020-01-01"

    from bookmind.rag.service import RAGSearcher
    searcher = RAGSearcher()
    searcher.load_index()
    hits = searcher.search_detailed(MARKER, top_k=10)
    assert hits and {h["doc_id"] for h in hits} == {current}, "the expired edition must not answer"
    assert "expired" not in {h["edition_status"] for h in hits}

    kept = searcher.search_detailed(MARKER, top_k=10, include_expired=True)
    assert expired_id in {h["doc_id"] for h in kept}


def test_when_only_expired_is_left_it_comes_back_with_a_warning(lib):
    """Silence would look like 'the library has no answer'; the passages plus a warning do not."""
    from bookmind.platform import editions

    path = put(lib, "ประกาศหมดอายุ.md", "# Old\n\n" + "\n".join(DOC_B) + f"\n\n{MARKER}")
    doc_id = database.db.add_document(filename=os.path.basename(path), book_title="ประกาศหมดอายุ",
                                      valid_to="2020-01-01")
    asyncio.run(Ingestor().process_document(doc_id, path, book_title="ประกาศหมดอายุ"))

    from bookmind.rag.service import RAGSearcher
    searcher = RAGSearcher()
    searcher.load_index()
    hits = searcher.search_detailed(MARKER, top_k=5)
    assert hits and {h["edition_status"] for h in hits} == {"expired"}
    warning = editions.validity_warning(hits)
    assert warning and "หมดอายุ" in warning


def test_same_year_is_not_a_replacement(lib):
    first, _ = ingest(lib, put(lib, "a-2567.md", "# A\n\n" + "\n".join(DOC_A)), title="เอกสาร A 2567")
    second, row = ingest(lib, put(lib, "a-2567b.md", "# B\n\n" + "\n".join(DOC_B)), title="เอกสาร A 2567")
    assert row["edition_year"] == 2024
    assert database.db.get_document(first)["edition_status"] == "current"   # equal year: nobody wins
