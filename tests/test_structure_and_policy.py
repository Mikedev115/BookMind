"""Structure-aware chunking, section metadata in the index, document filters/diversity and the
merge / rerank switches. Uses fake embedder+reranker adapters, so no model is downloaded."""
import os
import sys
import zlib

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from bookmind import config
from bookmind.ingest import Block
from bookmind.rag import registry
from bookmind.rag.base_search import hybrid_merge_rrf
from bookmind.rag.index_meta import ChunkDocs
from bookmind.rag.pipeline import RetrievalPipeline
from bookmind.rag.creator import RAGCreator, TextChunker


class FakeEmbedder:
    def __init__(self, name):
        self.name = name
        self.dim = 128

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


class SpyReranker:
    def __init__(self, name):
        self.name = name
        self.calls = 0

    def score(self, query, documents):
        self.calls += 1
        return [0.5] * len(documents)


# built-in adapters register on first use; force that now so the fakes are the newest (and win)
registry.available("embedder")
registry.register_embedder("fakes", FakeEmbedder, matches=lambda n: n.startswith("fakes-embed"))
registry.register_reranker("fakes", SpyReranker, matches=lambda n: n.startswith("fakes-rerank"))


@pytest.fixture()
def env(tmp_path, monkeypatch):
    settings = {"embedding_model": "fakes-embed-a", "reranker_model": "fakes-rerank",
                "keyword_tokenizer": "char-ngram", "relevance_threshold": "0.0"}
    monkeypatch.setattr(config, "_db_raw", lambda k: settings.get(k))
    for name in ("EMBEDDING_MODEL", "RERANKER_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(config, "STORAGE_DIR", str(tmp_path))
    return settings


# ── chunk_blocks ────────────────────────────────
def test_chunk_blocks_records_the_section_and_keeps_a_table_whole():
    blocks = [
        Block("บทที่ 1 นิสัย", kind="heading", level=1, page=1),
        Block("ย่อหน้าแรกของบท " * 20, page=1),
        Block("| นิสัย | ผล |\n| อ่านหนังสือ | ความรู้ |", kind="table", page=2),
        Block("บทที่ 2 ระบบ", kind="heading", level=1, page=5),
        Block("ย่อหน้าที่สองของเล่ม " * 20, page=5),
    ]
    pairs = TextChunker().chunk_blocks(blocks, metadata_prefix="[T]")
    texts = [text for text, _meta in pairs]
    metas = [meta for _text, meta in pairs]

    assert texts[0].startswith("[T]\nบทที่ 1 นิสัย")
    assert metas[0]["heading_path"] == "บทที่ 1 นิสัย" and metas[0]["section_id"] == 1

    table_texts = [text for text in texts if "| อ่านหนังสือ |" in text]
    assert len(table_texts) == 1
    assert "ย่อหน้าแรก" not in table_texts[0]        # the table does not share a chunk

    assert metas[-1]["section_id"] == 2
    assert metas[-1]["heading_path"] == "บทที่ 2 ระบบ"
    assert metas[-1]["page_from"] == 5 and metas[-1]["page_to"] == 5


def test_pdf_bookmarks_turn_into_sections_by_page():
    """A text-only PDF has no heading blocks; its bookmarks (page numbers only) must still give
    sections, otherwise the whole book is section 0 and read_section has nothing to read."""
    metas = [{"heading_path": "", "section_id": 0, "page_from": 1},
             {"heading_path": "", "section_id": 0, "page_from": 2},
             {"heading_path": "", "section_id": 0, "page_from": 5}]
    toc = [{"level": 1, "title": "บทที่ 1", "page": 1},
           {"level": 1, "title": "Chapter 2", "page": 3}]
    out = RAGCreator._sections_from_toc(metas, toc)
    assert [meta["section_id"] for meta in out] == [1, 1, 2]
    assert out[2]["heading_path"] == "Chapter 2"


def test_sections_from_toc_leaves_a_parsed_outline_alone():
    metas = [{"heading_path": "บทที่ 1", "section_id": 4, "page_from": 1}]
    toc = [{"level": 1, "title": "อื่น", "page": 1}]
    assert RAGCreator._sections_from_toc(metas, toc)[0]["section_id"] == 4


def test_nested_headings_make_a_path():
    blocks = [Block("บทที่ 1", kind="heading", level=1),
              Block("เนื้อหายาวของบท " * 40),          # fills the chapter chunk past a third
              Block("1.1 นิสัย", kind="heading", level=2),
              Block("เนื้อหาของหัวข้อย่อย " * 30)]
    _texts, metas = zip(*TextChunker().chunk_blocks(blocks))
    assert metas[-1]["heading_path"] == "บทที่ 1 > 1.1 นิสัย"
    assert metas[-1]["section_id"] == 2


def test_a_short_chapter_keeps_its_opening_heading():
    blocks = [Block("บทที่ 1", kind="heading", level=1),
              Block("1.1 นิสัย", kind="heading", level=2),
              Block("เนื้อหาสั้น ๆ")]
    _texts, metas = zip(*TextChunker().chunk_blocks(blocks))
    assert len(metas) == 1                       # a heading only breaks once the chunk is a third full
    assert metas[0]["section_id"] == 1 and metas[0]["heading_path"] == "บทที่ 1"


def test_a_long_table_is_split_between_rows_not_inside_one():
    rows = "\n".join(f"| แถวที่ {i} | {'x' * 60} |" for i in range(12))
    blocks = [Block(rows, kind="table")]
    pieces = [text for text, _meta in TextChunker().chunk_blocks(blocks)]
    assert len(pieces) > 1
    for piece in pieces:
        for line in piece.splitlines():
            assert line.startswith("|") and line.endswith("|")


def test_plain_text_chunking_is_unchanged_for_a_document_without_headings():
    chunker = TextChunker()
    text = "ประโยคหนึ่งของหนังสือ " * 60 + "\n" + "อีกย่อหน้าหนึ่ง " * 40
    old = chunker.chunk(text, metadata_prefix="[T]")
    new = [t for t, _m in chunker.chunk_blocks([Block(text)], metadata_prefix="[T]")]
    assert new == old


# ── ChunkDocs metadata ─────────────────────────
def test_chunkdocs_carries_sections_and_reads_a_legacy_file():
    docs = ChunkDocs()
    docs.append(2, 7, "A", None, headings=["h1", "h2"], sections=[1, 2], pages=[[1, 2], [3, 3]])
    assert docs.heading(1) == "h2" and docs.section(0) == 1 and docs.page_range(1) == [3, 3]
    assert docs.chunks_of_section(0, 2) == [1]

    again = ChunkDocs.from_json(docs.to_json())
    assert again.section(1) == 2 and again.heading(0) == "h1"

    legacy = ChunkDocs.from_json({"documents": [{"doc_id": 1, "title": "L", "category": None}],
                                  "chunk_doc": [0, 0]})
    assert legacy.heading(0) is None and legacy.section(1) is None
    legacy.remove(doc_id=1)
    assert legacy.headings == [] and legacy.sections == [] and legacy.pages == []


def test_document_index_matches_by_id_or_title():
    docs = ChunkDocs()
    docs.append(1, 11, "Fruit Book", "Food")
    docs.append(1, 12, "Rust Book", "Tech")
    assert docs.document_index(doc_id=12) == 1
    assert docs.document_index(title="rust") == 1
    assert docs.document_index(title="nothing") is None


# ── fusion ─────────────────────────────────────
def test_rrf_prefers_a_chunk_both_lists_rank_high():
    merged = hybrid_merge_rrf({0: 0.9, 1: 0.8}, {1: 30.0, 2: 20.0}, k=60)
    assert max(merged, key=merged.get) == 1
    assert merged[1] > merged[0] > merged[2]


# ── pipeline wiring ────────────────────────────
def build_two_documents():
    creator = RAGCreator()
    creator.update_index(
        ["Apple pie needs apples and cinnamon", "Orchards grow apples for cider"],
        doc_id=1, title="Fruit Book", category="Food",
        chunk_meta=[{"heading_path": "Apples", "section_id": 1, "page_from": 1, "page_to": 2},
                    {"heading_path": "Apples", "section_id": 1, "page_from": 3, "page_to": 3}])
    creator.update_index(
        ["Rust is a systems programming language", "Cargo builds Rust crates quickly"],
        doc_id=2, title="Rust Book", category="Tech",
        chunk_meta=[{"heading_path": "Rust", "section_id": 1, "page_from": 1, "page_to": 1},
                    {"heading_path": "Cargo", "section_id": 2, "page_from": 2, "page_to": 2}])
    return creator


def test_search_can_be_narrowed_to_one_document(env):
    build_two_documents()
    pipeline = RetrievalPipeline()
    pipeline.load_index()

    only_fruit = pipeline.search_detailed("apple", top_k=5, titles=["Fruit"])
    assert only_fruit and all(hit["title"] == "Fruit Book" for hit in only_fruit)
    only_tech = pipeline.search_detailed("apple", top_k=5, categories=["Tech"])
    assert all(hit["title"] == "Rust Book" for hit in only_tech)


def test_sections_and_outline_come_back_from_the_index(env):
    build_two_documents()
    pipeline = RetrievalPipeline()
    pipeline.load_index()

    doc = pipeline.resolve_document(title="rust")
    assert doc["title"] == "Rust Book" and doc["chunks"] == 2

    section_two = pipeline.section_chunks(title="Rust Book", section_id=2)
    assert [chunk["text"] for chunk in section_two] == ["Cargo builds Rust crates quickly"]

    outline = pipeline.outline(title="Rust Book")
    assert [entry["title"] for entry in outline] == ["Rust", "Cargo"]
    assert outline[1]["section"] == 2


def test_outline_prefers_the_toc_recorded_at_ingest(env):
    creator = build_two_documents()
    creator.parse_provenance["Rust Book"] = {
        "parser": "docling", "toc": [{"level": 1, "title": "บทที่ 1 Rust", "page": 1, "section": 1}]}
    creator.update_index(["Cargo builds Rust crates quickly"], doc_id=2, title="Rust Book",
                         category="Tech",
                         chunk_meta=[{"heading_path": "Cargo", "section_id": 2,
                                      "page_from": 2, "page_to": 2}])
    pipeline = RetrievalPipeline()
    pipeline.load_index()
    assert [entry["title"] for entry in pipeline.outline(title="Rust Book")] == ["บทที่ 1 Rust"]


def test_diversity_caps_how_many_chunks_one_book_contributes(env, monkeypatch):
    build_two_documents()
    pipeline = RetrievalPipeline()
    pipeline.load_index()
    monkeypatch.setattr(config, "DIVERSITY_MAX_PER_DOC", 1)
    hits = pipeline.search_detailed("apple rust cargo orchard language", top_k=4)
    per_doc = {}
    for hit in hits:
        per_doc[hit["title"]] = per_doc.get(hit["title"], 0) + 1
    assert hits and max(per_doc.values()) <= 1


def test_rerank_mode_never_skips_the_reranker(env, monkeypatch):
    build_two_documents()
    pipeline = RetrievalPipeline()
    pipeline.load_index()
    monkeypatch.setattr(config, "RERANK_SCORE_GAP", 10.0)      # auto would always rerank
    monkeypatch.setattr(config, "RERANK_MODE", "never")
    pipeline.search_detailed("apple")
    assert pipeline._reranker.calls == 0

    monkeypatch.setattr(config, "RERANK_MODE", "always")
    pipeline.search_detailed("apple")
    assert pipeline._reranker.calls == 1


def test_rrf_mode_still_returns_usable_scores(env, monkeypatch):
    build_two_documents()
    pipeline = RetrievalPipeline()
    pipeline.load_index()
    monkeypatch.setattr(config, "HYBRID_MERGE", "rrf")
    hits = pipeline.search_detailed("apple pie", top_k=3)
    assert hits and all(0.0 < hit["score"] <= 1.0 for hit in hits)


def test_unknown_merge_mode_falls_back_to_weighted(env, monkeypatch):
    build_two_documents()
    pipeline = RetrievalPipeline()
    pipeline.load_index()
    monkeypatch.setattr(config, "HYBRID_MERGE", "bogus")
    assert pipeline.search_detailed("apple pie", top_k=2)
