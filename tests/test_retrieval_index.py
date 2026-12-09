"""Index safety (meta mismatch), chunk->document map, neighbors/list_documents, and hot reload
on a tiny index built with fake embedder/reranker adapters (no model download)."""
import json
import os
import sys
import zlib

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bookmind import config
from bookmind.rag import registry
from bookmind.rag.index_meta import ChunkDocs, IndexMismatchError, IndexPaths, read_meta
from bookmind.rag.pipeline import RetrievalPipeline
from bookmind.rag.reranker import should_rerank
from bookmind.rag.creator import RAGCreator
from bookmind.rag.service import RAGSearcher


class FakeEmbedder:
    """Hashes character trigrams into a 64-d vector. 'fake-embed-X' -> fingerprint X."""
    def __init__(self, name):
        self.name = name
        self.dim = 128 if name.endswith("-wide") else 64

    def describe(self):
        return {"model": self.name, "family": "fake", "document_format": "none", "query_format": "none"}

    @property
    def dimension(self):
        return self.dim

    def _vec(self, text):
        v = np.zeros(self.dim, dtype="float32")
        t = text.lower()
        for i in range(len(t) - 2):
            v[zlib.crc32(t[i:i + 3].encode()) % self.dim] += 1
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_queries(self, texts):
        return np.stack([self._vec(t) for t in texts])

    def embed_documents(self, texts, batch_size=None, show_progress=False):
        return np.stack([self._vec(t) for t in texts])


class FakeReranker:
    def __init__(self, name):
        self.name = name

    def score(self, query, documents):
        q = set(query.lower().split())
        return [len(q & set(d.lower().split())) / max(len(q), 1) for d in documents]


# built-in adapters register on first use; force that now so the fakes are the newest (and win)
registry.available("embedder")
registry.register_embedder("fake", FakeEmbedder, matches=lambda n: n.startswith("fake-embed"))
registry.register_reranker("fake", FakeReranker, matches=lambda n: n.startswith("fake-rerank"))


@pytest.fixture
def env(tmp_path, monkeypatch):
    settings = {"embedding_model": "fake-embed-a", "reranker_model": "fake-rerank",
                "keyword_tokenizer": "char-ngram", "relevance_threshold": "0.0"}
    monkeypatch.setattr(config, "_db_raw", lambda k: settings.get(k))
    for v in ("EMBEDDING_MODEL", "RERANKER_MODEL"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setattr(config, "STORAGE_DIR", str(tmp_path))
    monkeypatch.setattr(config, "RERANK_SCORE_GAP", 10.0, raising=False)   # always rerank
    return settings


DOC_A = ["Apples are red fruit grown in orchards", "Orchards need bees for pollination of apples",
         "Apple pie is baked with sugar and cinnamon"]
DOC_B = ["Rust is a systems programming language", "Cargo builds Rust projects and manages crates"]


def build_two_docs():
    c = RAGCreator()
    assert c.update_index(DOC_A, doc_id=11, title="Fruit Book", category="Food")
    assert c.update_index(DOC_B, doc_id=12, title="Rust Book", category="Tech")
    return c


# ── pure mapping ───────────────────────────────
def test_chunkdocs_neighbors_and_listing():
    d = ChunkDocs()
    d.append(3, 1, "A", "x")
    d.append(2, 2, "B", None)
    assert d.neighbor_ids(1, 1, 1) == [0, 1, 2]
    assert d.neighbor_ids(2, 1, 1) == [1, 2]            # does not cross into document B
    assert d.neighbor_ids(3, 1, 0) == [3]
    assert d.neighbor_ids(4, 5, 5) == [3, 4] and d.neighbor_ids(99) == []
    assert d.list_documents() == [
        {"title": "A", "category": "x", "chunks": 3, "first_id": 0, "doc_id": 1,
         "year": None, "edition_status": "unknown", "family": None},
        {"title": "B", "category": None, "chunks": 2, "first_id": 3, "doc_id": 2,
         "year": None, "edition_status": "unknown", "family": None}]


def test_should_rerank_gap():
    assert should_rerank({1: 1.0, 2: 0.95}, 0.15) == (True, pytest.approx(0.05))
    assert should_rerank({1: 1.0, 2: 0.2}, 0.15)[0] is False
    assert should_rerank({1: 1.0}, 0.15)[0] is False


# ── end to end on a tiny index ─────────────────
def test_build_search_and_document_access(env):
    build_two_docs()
    s = RAGSearcher()
    s.load_index()
    hits = s.search_detailed("Rust crates", top_k=3)
    assert hits[0]["title"] == "Rust Book" and hits[0]["id"] in (3, 4)
    assert set(hits[0]) >= {"id", "text", "score", "title"}
    assert all(0.0 <= h["score"] <= 1.0 for h in hits)
    assert s.search("pollination of apples", top_k=2)[0][0] == DOC_A[1]
    assert s.get_chunk(0)["text"] == DOC_A[0] and s.get_chunk(99) is None
    assert [c["id"] for c in s.neighbors(2, before=5, after=5)] == [0, 1, 2]   # stays in "Fruit Book"
    assert [c["id"] for c in s.neighbors(3, before=1, after=1)] == [3, 4]
    assert s.list_documents() == [
        {"title": "Fruit Book", "category": "Food", "chunks": 3, "first_id": 0, "doc_id": 11,
         "year": None, "edition_status": "unknown", "family": None},
        {"title": "Rust Book", "category": "Tech", "chunks": 2, "first_id": 3, "doc_id": 12,
         "year": None, "edition_status": "unknown", "family": None}]


def test_no_index_raises_filenotfound(env):
    with pytest.raises(FileNotFoundError):
        RAGSearcher().load_index()
    with pytest.raises(FileNotFoundError):
        RAGSearcher().search_detailed("x")


def test_meta_is_written_with_models_formats_and_chunking(env):
    build_two_docs()
    meta = read_meta(IndexPaths(config.STORAGE_DIR, config.INDEX_NAME))
    assert meta["embedding"]["model"] == "fake-embed-a" and meta["embedding"]["dimension"] == 64
    assert meta["embedding"]["document_format"] == "none"
    assert meta["keyword"]["tokenizer"] == "char-ngram" and meta["keyword"]["params"]["variant"] == "okapi"
    assert meta["chunks"] == 5 and "chunk_size" in meta["chunking"]


def test_embedding_model_change_raises_clear_error(env):
    build_two_docs()
    env["embedding_model"] = "fake-embed-b"
    with pytest.raises(IndexMismatchError) as e:
        RAGSearcher().load_index()
    msg = str(e.value)
    assert "rebuild" in msg and "rebuild index" in msg and "ต้อง rebuild index" in msg


def test_dimension_change_raises(env):
    build_two_docs()
    env["embedding_model"] = "fake-embed-a-wide"
    with pytest.raises(IndexMismatchError):
        RAGSearcher().load_index()


def test_update_index_refuses_to_append_with_other_model(env):
    build_two_docs()
    env["embedding_model"] = "fake-embed-b"
    with pytest.raises(IndexMismatchError):
        RAGCreator().update_index(["more text"], doc_id=1, title="X")


def test_missing_meta_is_a_mismatch(env):
    build_two_docs()
    os.remove(IndexPaths(config.STORAGE_DIR, config.INDEX_NAME).meta)
    with pytest.raises(IndexMismatchError):
        RAGSearcher().load_index()


def test_bm25_settings_change_rebuilds_keyword_side_without_error(env):
    build_two_docs()
    paths = IndexPaths(config.STORAGE_DIR, config.INDEX_NAME)
    s = RAGSearcher()
    s.load_index()
    env["keyword_tokenizer"] = "simple"
    env["bm25_k1"] = "1.2"
    assert s.reload_index() is True                       # hot reload picks the change up
    meta = read_meta(paths)
    assert meta["keyword"]["tokenizer"] == "simple" and meta["keyword"]["params"]["k1"] == 1.2
    assert meta["embedding"]["model"] == "fake-embed-a"   # embedding side untouched
    assert s.search_detailed("Rust crates", 2)[0]["title"] == "Rust Book"
    os.remove(paths.keyword)                              # derived data may disappear
    s2 = RAGSearcher(); s2.load_index()
    assert os.path.exists(paths.keyword)


def test_hot_reload_sees_new_document_and_failed_reload_keeps_old_index(env):
    c = RAGCreator()
    c.update_index(DOC_A, doc_id=1, title="Fruit")
    s = RAGSearcher(); s.load_index()
    assert len(s.list_documents()) == 1
    c.update_index(DOC_B, doc_id=2, title="Rust")
    assert s.reload_index() and len(s.list_documents()) == 2
    env["embedding_model"] = "fake-embed-b"
    assert s.reload_index() is False and isinstance(s.pipeline.last_error, IndexMismatchError)
    assert len(s.list_documents()) == 2                    # previous state still served


def test_importing_searcher_loads_no_models():
    import subprocess
    code = ("import sys, bookmind.rag.service as rag_searcher, bookmind.rag.creator as rag_creator; "
            "assert 'sentence_transformers' not in sys.modules and 'torch' not in sys.modules, 'models imported'")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    assert r.returncode == 0, r.stderr
