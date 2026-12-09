"""The vector store on its own: ids, payload, search, delete — no model, no server.

Everything runs on a temp folder with the fake embedder from test_retrieval_index, so
this suite proves the Qdrant wiring without downloading weights or starting Qdrant.
Run:  .venv/bin/python -m pytest tests/test_qdrant_store.py -q
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bookmind import config
import bookmind.platform.db as database
from bookmind.rag import registry

registry._ensure_builtins()   # built-ins first, so the fakes registered below win
from test_retrieval_index import DOC_A, DOC_B  # noqa: E402,F401  (registers fakes)

from bookmind.rag.creator import RAGCreator  # noqa: E402
from bookmind.rag.index_meta import IndexPaths, read_meta  # noqa: E402
from bookmind.rag.service import RAGSearcher  # noqa: E402
from bookmind.rag.stores.qdrant import QdrantStore, StoreLocked  # noqa: E402,F401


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
    os.makedirs(config.STORAGE_DIR, exist_ok=True)

    class Lib:
        paths = IndexPaths(config.STORAGE_DIR, config.INDEX_NAME)
        root = tmp_path

    return Lib


def test_building_writes_a_marker_and_a_collection_named_after_the_model(lib):
    creator = RAGCreator()
    creator.update_index(DOC_A, doc_id=11, title="Fruit Book", category="Food")
    store = QdrantStore(lib.paths)
    assert store.exists
    assert store.collection.endswith(f"_{store.dimension}")     # the collection is named for its dimension
    assert "fake_embed_a" in store.collection           # a model change cannot reuse these vectors
    assert store.count() == len(DOC_A)
    assert (read_meta(lib.paths) or {}).get("store", {}).get("kind") == "qdrant"


def test_texts_come_back_in_chunk_id_order_with_the_document_in_the_payload(lib):
    creator = RAGCreator()
    creator.update_index(DOC_A, doc_id=11, title="Fruit Book", category="Food")
    creator.update_index(DOC_B, doc_id=12, title="Rust Book", category="Tech")
    store = QdrantStore(lib.paths)
    assert store.texts() == DOC_A + DOC_B                   # ids are the list positions

    point = store.client.retrieve(store.collection, ids=[0], with_payload=True, with_vectors=False)[0]
    assert point.payload["title"] == "Fruit Book" and point.payload["doc_id"] == 11
    assert point.payload["chunk_index"] == 0 and point.payload["text"] == DOC_A[0]


def test_search_and_read_go_through_the_store(lib):
    creator = RAGCreator()
    creator.update_index(DOC_A, doc_id=11, title="Fruit Book", category="Food")
    searcher = RAGSearcher()
    searcher.load_index()
    hits = searcher.search_detailed("pollination of apples", top_k=3)
    assert hits and hits[0]["doc_id"] == 11 and isinstance(hits[0]["id"], int)
    assert searcher.get_chunk(hits[0]["id"])["text"] == hits[0]["text"]
    assert searcher.neighbors(hits[0]["id"], before=1, after=1)


def test_deleting_a_document_renumbers_the_survivors(lib):
    creator = RAGCreator()
    creator.update_index(DOC_A, doc_id=11, title="Fruit Book", category="Food")
    creator.update_index(DOC_B, doc_id=12, title="Rust Book", category="Tech")
    assert creator.remove_document(11) == len(DOC_A)
    store = QdrantStore(lib.paths)
    assert store.count() == len(DOC_B) and store.texts() == DOC_B
    searcher = RAGSearcher()
    searcher.load_index()
    assert searcher.get_chunk(len(DOC_B)) is None            # nothing left behind


def test_an_index_with_no_marker_reports_that_it_does_not_exist(lib):
    searcher = RAGSearcher()
    with pytest.raises(FileNotFoundError):
        searcher.load_index()
