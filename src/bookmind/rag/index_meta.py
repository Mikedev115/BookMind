"""
On-disk layout, compatibility meta and chunk->document mapping of the index.

    storage/qdrant/            the vectors and chunk texts (Qdrant, local mode; rag/stores/qdrant.py)
    storage/<name>.store.json   which collection the index lives in
    storage/<name>_keyword.pkl  keyword-retriever state (derived; rebuilt automatically when stale)
    storage/<name>_docs.json    chunk id -> document (doc id / title / category)
    storage/<name>_meta.json    which models/settings built the index — its presence means the index is complete
"""
from __future__ import annotations

import json
import os
import tempfile
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

META_SCHEMA = 1


class IndexMismatchError(RuntimeError):
    """Index on disk was built with a different embedding model/format than the configured one."""


@dataclass(frozen=True)
class IndexPaths:
    storage_dir: str
    index_name: str

    def _p(self, suffix: str) -> str:
        return os.path.join(self.storage_dir, f"{self.index_name}{suffix}")

    @property
    def store(self): return self._p(".store.json")

    @property
    def data(self): return self._p("_data.pkl")
    @property
    def keyword(self): return self._p("_keyword.pkl")
    @property
    def docs(self): return self._p("_docs.json")
    @property
    def meta(self): return self._p("_meta.json")


def atomic_write(path: str, write_fn, mode: str = "wb"):
    """write_fn(file_obj) into a temp file, then rename over `path` (readers never see half a file)."""
    d = os.path.dirname(path) or "."
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".tmp-")
    try:
        with os.fdopen(fd, mode, **({"encoding": "utf-8"} if "b" not in mode else {})) as f:
            write_fn(f)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


# ── meta ──────────────────────────────────────
def read_meta(paths: IndexPaths) -> Optional[Dict[str, Any]]:
    try:
        with open(paths.meta, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return None


def write_meta(paths: IndexPaths, meta: Dict[str, Any]):
    atomic_write(paths.meta, lambda f: json.dump(meta, f, ensure_ascii=False, indent=2), mode="w")


def build_meta(embedder_desc: Dict[str, Any], dimension: int, keyword_desc: Dict[str, Any],
               n_chunks: int, chunk_size: int, chunk_overlap: int,
               created_at: Optional[float] = None) -> Dict[str, Any]:
    return {
        "schema": META_SCHEMA,
        "embedding": {**embedder_desc, "dimension": int(dimension)},
        "keyword": keyword_desc,
        "chunking": {"chunk_size": chunk_size, "chunk_overlap": chunk_overlap, "structure": True},
        "chunks": int(n_chunks),
        "created_at": created_at or time.time(),
        "updated_at": time.time(),
    }


def check_embedding_compat(meta: Optional[Dict[str, Any]], embedder_desc: Dict[str, Any], index_dim: int):
    """
    Raise IndexMismatchError when vectors in the index cannot be compared with what the configured
    embedder produces (model, dimension or document format differ). Keyword/BM25 changes are NOT
    checked here: that side is rebuilt automatically.
    """
    if meta is None:
        raise IndexMismatchError(
            "ไม่พบไฟล์ meta ของ index (ไม่รู้ว่าสร้างด้วยโมเดลอะไร) — ต้อง rebuild index "
            "(`bookmind index --force`)\n"
            "Index has no meta file, so its embedding model is unknown — rebuild the index "
            "(`bookmind index --force`)."
        )
    emb = meta.get("embedding", {})
    problems = []
    if emb.get("model") != embedder_desc.get("model"):
        problems.append(f"model: index='{emb.get('model')}' configured='{embedder_desc.get('model')}'")
    if int(emb.get("dimension", -1)) != int(index_dim):
        problems.append(f"dimension: meta={emb.get('dimension')} index={index_dim}")
    if emb.get("document_format") != embedder_desc.get("document_format"):
        problems.append(f"document_format: index={emb.get('document_format')!r} "
                        f"configured={embedder_desc.get('document_format')!r}")
    if problems:
        raise IndexMismatchError(
            "Index ถูกสร้างด้วย Embedding ที่ไม่ตรงกับการตั้งค่าปัจจุบัน — ต้อง rebuild index "
            "(`bookmind index --force` หรืออัปโหลดเอกสารใหม่)\n"
            "Index was built with a different embedding setup than the configured one — rebuild required "
            "(`bookmind index --force`). Differences: " + "; ".join(problems)
        )


# ── chunk -> document mapping ─────────────────
class ChunkDocs:
    """documents: [{'doc_id','title','category'}]; chunk_doc[i] = index into documents for chunk i.

    headings/sections/pages are one entry per chunk and may be missing (an index built before
    structure-aware chunking, or a source with no headings) — every reader treats None as "unknown".
    """

    def __init__(self, documents: Optional[List[Dict[str, Any]]] = None, chunk_doc: Optional[List[int]] = None,
                 headings: Optional[List[Any]] = None, sections: Optional[List[Any]] = None,
                 pages: Optional[List[Any]] = None):
        self.documents: List[Dict[str, Any]] = documents or []
        self.chunk_doc: List[int] = chunk_doc or []
        self.headings: List[Any] = headings or []
        self.sections: List[Any] = sections or []
        self.pages: List[Any] = pages or []
        self._chunks_of: Optional[Dict[int, List[int]]] = None
        self._align()

    @staticmethod
    def _fit(items: Optional[List[Any]], n: int) -> List[Any]:
        items = list(items or [])
        return items + [None] * (n - len(items)) if len(items) < n else items[:n]

    def _align(self):
        n = len(self.chunk_doc)
        self.headings, self.sections, self.pages = (self._fit(self.headings, n),
                                                    self._fit(self.sections, n),
                                                    self._fit(self.pages, n))

    def __len__(self):
        return len(self.chunk_doc)

    def append(self, n_chunks: int, doc_id=None, title: str = "", category: Optional[str] = None,
               headings: Optional[List[Any]] = None, sections: Optional[List[Any]] = None,
               pages: Optional[List[Any]] = None, edition: Optional[dict] = None):
        entry = {"doc_id": doc_id, "title": title or "", "category": category}
        if edition:
            entry["year"] = edition.get("year")
            entry["edition_status"] = edition.get("edition_status") or "unknown"
            entry["family"] = edition.get("family")
            entry["valid_to"] = edition.get("valid_to")
        self.documents.append(entry)
        self.chunk_doc.extend([len(self.documents) - 1] * n_chunks)
        self.headings.extend(self._fit(headings, n_chunks))
        self.sections.extend(self._fit(sections, n_chunks))
        self.pages.extend(self._fit(pages, n_chunks))
        self._chunks_of = None

    def pad_to(self, n_chunks: int):
        """Index and map must have equal length; legacy/unknown chunks go to an 'unknown' document."""
        if len(self.chunk_doc) < n_chunks:
            self.append(n_chunks - len(self.chunk_doc), None, "", None)
        self._align()

    def remove(self, doc_id: Optional[int] = None, titles=()) -> List[int]:
        """
        Drop one document and renumber the rest. Returns the removed chunk ids (old numbering), [] if nothing matched.
        Matches `doc_id` first; only when no entry carries that id does it fall back to entries WITHOUT a doc id
        whose title is in `titles` (indexes built before documents were registered have no ids).
        """
        targets = {i for i, d in enumerate(self.documents) if doc_id is not None and d.get("doc_id") == doc_id}
        wanted = {t for t in titles if t}
        if not targets and wanted:
            targets = {i for i, d in enumerate(self.documents) if d.get("doc_id") is None and d.get("title") in wanted}
        if not targets:
            return []
        removed = [cid for cid, d in enumerate(self.chunk_doc) if d in targets]
        gone = set(removed)
        self.headings = [v for i, v in enumerate(self.headings) if i not in gone]
        self.sections = [v for i, v in enumerate(self.sections) if i not in gone]
        self.pages = [v for i, v in enumerate(self.pages) if i not in gone]
        remap, kept_docs = {}, []
        for i, d in enumerate(self.documents):
            if i not in targets:
                remap[i] = len(kept_docs)
                kept_docs.append(d)
        self.chunk_doc = [remap[d] for d in self.chunk_doc if d not in targets]
        self.documents = kept_docs
        self._chunks_of = None
        return removed

    def _index(self) -> Dict[int, List[int]]:
        if self._chunks_of is None:
            m: Dict[int, List[int]] = {}
            for cid, d in enumerate(self.chunk_doc):
                m.setdefault(d, []).append(cid)
            self._chunks_of = m
        return self._chunks_of

    def info(self, chunk_id: int) -> Dict[str, Any]:
        if not 0 <= chunk_id < len(self.chunk_doc):
            return {"doc_id": None, "title": "", "category": None}
        return self.documents[self.chunk_doc[chunk_id]]

    def document_index(self, doc_id=None, title=None) -> Optional[int]:
        """Index into documents for a doc id or a title substring (what the agent typed)."""
        folded = str(title or "").strip().casefold()
        for i, doc in enumerate(self.documents):
            if doc_id is not None and doc.get("doc_id") == doc_id:
                return i
            if folded and folded in str(doc.get("title") or "").casefold():
                return i
        return None

    def heading(self, chunk_id: int) -> Optional[str]:
        return self.headings[chunk_id] if 0 <= chunk_id < len(self.headings) else None

    def section(self, chunk_id: int) -> Optional[int]:
        return self.sections[chunk_id] if 0 <= chunk_id < len(self.sections) else None

    def page_range(self, chunk_id: int) -> Optional[List[Any]]:
        return self.pages[chunk_id] if 0 <= chunk_id < len(self.pages) else None

    def chunk_ids(self, doc_index: int) -> List[int]:
        return list(self._index().get(doc_index, []))

    def chunks_of_section(self, doc_index: int, section_id: int) -> List[int]:
        return [cid for cid in self.chunk_ids(doc_index) if self.section(cid) == section_id]

    def chunk_positions(self) -> List[int]:
        """Position of each chunk inside its own document (0-based), indexed by chunk id."""
        pos = [0] * len(self.chunk_doc)
        for ids in self._index().values():
            for place, cid in enumerate(ids):
                pos[cid] = place
        return pos

    def neighbor_ids(self, chunk_id: int, before: int = 1, after: int = 1) -> List[int]:
        """Chunk ids around chunk_id (inclusive) within the SAME document, in order."""
        if not 0 <= chunk_id < len(self.chunk_doc):
            return []
        ids = self._index()[self.chunk_doc[chunk_id]]
        pos = ids.index(chunk_id)
        return ids[max(0, pos - max(0, before)): pos + max(0, after) + 1]

    def list_documents(self) -> List[Dict[str, Any]]:
        out = []
        for d_idx, ids in sorted(self._index().items(), key=lambda kv: kv[1][0]):
            d = self.documents[d_idx]
            out.append({"title": d["title"], "category": d["category"], "chunks": len(ids),
                        "first_id": ids[0], "doc_id": d["doc_id"],
                        "year": d.get("year"),
                        "edition_status": d.get("edition_status") or "unknown",
                        "family": d.get("family")})
        return out

    def to_json(self) -> Dict[str, Any]:
        return {"documents": self.documents, "chunk_doc": self.chunk_doc,
                "headings": self.headings, "sections": self.sections, "pages": self.pages}

    @classmethod
    def from_json(cls, obj: Dict[str, Any]) -> "ChunkDocs":
        return cls(list(obj.get("documents", [])), list(obj.get("chunk_doc", [])),
                   list(obj.get("headings") or []), list(obj.get("sections") or []),
                   list(obj.get("pages") or []))


def read_docs(paths: IndexPaths) -> ChunkDocs:
    try:
        with open(paths.docs, "r", encoding="utf-8") as f:
            return ChunkDocs.from_json(json.load(f))
    except FileNotFoundError:
        return ChunkDocs()


def write_docs(paths: IndexPaths, docs: ChunkDocs):
    atomic_write(paths.docs, lambda f: json.dump(docs.to_json(), f, ensure_ascii=False), mode="w")
