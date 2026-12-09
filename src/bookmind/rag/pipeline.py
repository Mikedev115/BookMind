"""
Retrieval pipeline: hybrid search (dense + keyword) -> adaptive rerank, plus chunk/document access.

Models are never loaded at import or construction time: the embedder/reranker weights load on
first use. load_index() raises FileNotFoundError when no index has been built, and
IndexMismatchError when the index was built with a different embedding setup. Settings
(model names, BM25 params, tokenizer) are re-read on every load_index(), so a hot reload
applies changes made in Settings.
"""
from __future__ import annotations

import gc
import logging
import os
import pickle
import sys
import threading
from dataclasses import dataclass
from datetime import date
from typing import Any, Dict, List, Optional, Tuple

from bookmind import config
from bookmind.platform import editions
from bookmind.rag.base_search import hybrid_merge, hybrid_merge_rrf
from bookmind.rag.index_meta import (
    ChunkDocs, IndexPaths, atomic_write, check_embedding_compat, read_docs, read_meta, write_meta,
)
from bookmind.platform import editions
from bookmind.rag.registry import create_embedder, create_keyword_retriever, create_reranker
from bookmind.rag.reranker import should_rerank
from bookmind.rag.stores.qdrant import QdrantStore

log = logging.getLogger(__name__)


@dataclass
class _State:
    dense: Any          # QdrantStore: search(embedder, query, k) -> {chunk_id: score}
    data: List[str]
    docs: ChunkDocs
    keyword: Any
    meta: Dict[str, Any]


def _free_gpu():
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


class RetrievalPipeline:
    def __init__(self, storage_dir: str = None, index_name: str = None,
                 embedding_model: str = None, reranker_model: str = None):
        self.storage_dir = storage_dir
        self.index_name = index_name
        self._embedding_override = embedding_model
        self._reranker_override = reranker_model
        self._embedder = None
        self._reranker = None
        self._state: Optional[_State] = None
        self._lock = threading.RLock()

    # ── state accessors ─────────────────────────
    @property
    def data(self) -> List[str]:
        return self._state.data if self._state else []

    @property
    def docs(self) -> ChunkDocs:
        return self._state.docs if self._state else ChunkDocs()

    @property
    def meta(self) -> Optional[Dict[str, Any]]:
        return self._state.meta if self._state else None

    def _paths(self, storage_dir=None, index_name=None) -> IndexPaths:
        if storage_dir:
            self.storage_dir = storage_dir
        if index_name:
            self.index_name = index_name
        return IndexPaths(self.storage_dir or config.STORAGE_DIR, self.index_name or config.INDEX_NAME)

    # ── slot objects (cheap; weights load lazily inside) ──
    def _sync_models(self):
        emb_name = self._embedding_override or config.MODEL_EMBEDDING
        if self._embedder is None or self._embedder.name != emb_name:
            self._embedder = None
            _free_gpu()
            self._embedder = create_embedder(emb_name)
        rr_name = self._reranker_override or config.MODEL_RERANKER
        if self._reranker is None or self._reranker.name != rr_name:
            self._reranker = None
            _free_gpu()
            self._reranker = create_reranker(rr_name)

    # ── loading ─────────────────────────────────
    def load_index(self, storage_dir: str = None, index_name: str = None):
        paths = self._paths(storage_dir, index_name)
        with self._lock:
            if not os.path.exists(paths.store):      # the marker names the collection; written with the index
                raise FileNotFoundError(
                    f"No index at {paths.storage_dir}. Build one first (`bookmind index`).")
            self._sync_models()

            store = QdrantStore(paths)
            meta = read_meta(paths)
            store.open()                      # FileNotFoundError when the collection is missing
            check_embedding_compat(meta, self._embedder.describe(), store.dimension)

            data = store.texts()              # chunk texts, ordered by chunk id
            expected = int((meta or {}).get("chunks", len(data)))
            if len(data) != expected:
                log.warning("index meta says %d chunks but the collection holds %d — re-index to repair",
                            expected, len(data))
            docs = read_docs(paths)
            docs.pad_to(len(data))
            self._overlay_editions(docs)

            if not ((meta or {}).get("chunking") or {}).get("structure"):
                log.info("index has no section metadata (built before structure-aware chunking); "
                         "book_outline falls back to chunk headings — re-index to fill it")
            keyword = self._load_keyword(paths, data, meta)
            self._state = _State(store, data, docs, keyword, meta)
            log.info("Index ready: %d chunks, embedding=%s, keyword=%s, store=qdrant",
                     len(data), (meta or {}).get("embedding", {}).get("model"), meta["keyword"])

    @staticmethod
    def _load_keyword(paths: IndexPaths, data: List[str], meta: Dict[str, Any]):
        """Keyword side is derived from chunk text: rebuild it automatically when stale/missing."""
        kw = create_keyword_retriever()
        ok = False
        try:
            with open(paths.keyword, "rb") as f:
                state = pickle.load(f)
            ok = kw.load_state(state) and len(state.get("tokens", ())) == len(data)
        except (FileNotFoundError, EOFError, pickle.UnpicklingError, AttributeError, KeyError):
            ok = False
        if not ok:
            log.info("Rebuilding keyword index (%s)", kw.describe())
            kw.fit(data)
            try:
                atomic_write(paths.keyword, lambda f: pickle.dump(kw.export_state(), f))
            except OSError as e:
                log.warning("could not save keyword state: %s", e)
        if meta.get("keyword") != kw.describe():
            meta["keyword"] = kw.describe()
            try:
                write_meta(paths, meta)
            except OSError as e:
                log.warning("could not update index meta: %s", e)
        return kw

    def reload_index(self) -> bool:
        """Hot reload. Returns False (and sets .last_error) when it failed; the old index stays active."""
        self.last_error = None
        try:
            self.load_index()
            return True
        except Exception as e:
            self.last_error = e
            log.error("Reload failed: %s", e)
            return False

    last_error: Optional[Exception] = None

    def _ensure_loaded(self) -> _State:
        if self._state is None:
            self.load_index()
        return self._state

    # ── search ──────────────────────────────────
    def _allowed_documents(self, st, doc_ids=None, titles=None, categories=None):
        """Indexes into st.docs.documents that pass the filter; None when no filter was asked."""
        if not (doc_ids or titles or categories):
            return None
        wanted_titles = [str(t).casefold() for t in (titles or []) if str(t).strip()]
        wanted_cats = [str(c).casefold() for c in (categories or []) if str(c).strip()]
        allowed = set()
        for index, doc in enumerate(st.docs.documents):
            if doc_ids and doc.get("doc_id") in doc_ids:
                allowed.add(index)
                continue
            title = str(doc.get("title") or "").casefold()
            if wanted_titles and any(needle in title for needle in wanted_titles):
                allowed.add(index)
                continue
            category = str(doc.get("category") or "").casefold()
            if wanted_cats and any(c == category or c in category for c in wanted_cats):
                allowed.add(index)
        return allowed

    @staticmethod
    def _diversify(st, pairs: List[Tuple[int, float]], top_k: int) -> List[Tuple[int, float]]:
        """Cap how many chunks one document may contribute (DIVERSITY_MAX_PER_DOC, 0 = off).
        Comparative questions otherwise come back as ten chunks of the same book."""
        cap = int(config.DIVERSITY_MAX_PER_DOC or 0)
        if cap <= 0 or not pairs:
            return pairs[:top_k]
        if len({st.docs.chunk_doc[chunk_id] for chunk_id, _score in pairs}) <= 1:
            return pairs[:top_k]          # one document in play: a per-document cap would just cut it
        kept, per_doc = [], {}
        for chunk_id, score in pairs:
            doc = st.docs.chunk_doc[chunk_id]
            if per_doc.get(doc, 0) < cap:
                per_doc[doc] = per_doc.get(doc, 0) + 1
                kept.append((chunk_id, score))
        return kept[:top_k]

    def _search_ids(self, query: str, top_k: int, doc_ids=None, titles=None,
                    categories=None) -> List[Tuple[int, float]]:
        st = self._ensure_loaded()
        with self._lock:
            allowed = self._allowed_documents(st, doc_ids, titles, categories)
            fetch = top_k * 5 if allowed is not None else top_k
            dense = st.dense.search(self._embedder, query, fetch)
            kw = st.keyword.search(query, fetch)
            if allowed is not None:
                dense = {i: s for i, s in dense.items() if st.docs.chunk_doc[i] in allowed}
                kw = {i: s for i, s in kw.items() if st.docs.chunk_doc[i] in allowed}
            merge = str(config.HYBRID_MERGE or "weighted").lower()
            if merge == "rrf":
                merged = hybrid_merge_rrf(dense, kw, config.RRF_K)
            else:
                if merge != "weighted":
                    log.warning("unknown hybrid_merge %r; using weighted", merge)
                merged = hybrid_merge(dense, kw)
            ranked = sorted(merged, key=merged.get, reverse=True)[:top_k]
            if not ranked:
                return []
            mode = str(config.RERANK_MODE or "auto").lower()
            if mode not in ("auto", "always", "never"):
                log.warning("unknown rerank_mode %r; using auto", mode)
                mode = "auto"
            need = mode == "always"
            if mode == "auto":
                need, gap = should_rerank(merged)
                log.info("%s rerank (gap=%.3f, threshold %s)", "rerank" if need else "skip",
                         gap, config.RERANK_SCORE_GAP)
            if need:
                scores = self._reranker.score(query, [st.data[i] for i in ranked])
                pairs = sorted(zip(ranked, scores), key=lambda x: x[1], reverse=True)
                keep = [(i, float(s)) for i, s in pairs if s >= config.RELEVANCE_THRESHOLD]
            else:
                pairs = [(i, float(merged[i])) for i in ranked]
                if merge == "rrf":
                    keep = pairs          # rank-fusion scores are not on the threshold's scale
                else:
                    keep = [(i, s) for i, s in pairs if s >= config.RELEVANCE_THRESHOLD]
        return self._diversify(st, keep, top_k)

    def search(self, query: str, top_k: int = None, context_budget: int = None, **filters) -> List[Tuple[str, float]]:
        """Legacy shape: [(chunk text, score)]. context_budget is accepted and ignored."""
        top_k = top_k or config.TOP_K_RETRIEVAL
        data = self._ensure_loaded().data
        return [(data[i], s) for i, s in self._search_ids(query, top_k, **filters)]

    def search_detailed(self, query: str, top_k: int = None, doc_ids=None, titles=None,
                        categories=None, family=None, year=None, include_superseded=False,
                        include_expired=False) -> List[Dict[str, Any]]:
        """Ranked passages, one edition per family unless the caller asks otherwise.

        The policy exists because the worst failure here is not "an old document is in the index" but
        "one answer mixes last year's rule with this year's". Expired passages are dropped only when
        something else remains; when nothing else does they come back and `editions.validity_warning`
        says so, because a silent empty result would look like the library has no answer.
        """
        top_k = top_k or config.TOP_K_RETRIEVAL
        ids = self._search_ids(query, top_k, doc_ids=doc_ids, titles=titles, categories=categories)
        rows = [{**self._chunk(i), "score": s} for i, s in ids]
        return self._apply_edition_policy(rows, family=family, year=year,
                                          include_superseded=include_superseded,
                                          include_expired=include_expired, limit=top_k)

    @staticmethod
    def _overlay_editions(docs) -> None:
        """The documents table is the ledger for editions; the index copy can lag behind it — a
        document is marked superseded *after* its chunks were written. Without this overlay a
        search would call last year's edition "current" until the next rebuild."""
        try:
            from bookmind.platform.db import db

            rows = db.get_all_documents()
        except Exception:      # storage-only build (tests, a fresh machine): the index copy stands
            return
        by_id = {row["id"]: row for row in rows}
        for doc in docs.documents:
            row = by_id.get(doc.get("doc_id"))
            if not row:
                continue
            doc["year"] = row.get("edition_year")
            doc["edition_status"] = row.get("edition_status") or "unknown"
            doc["family"] = row.get("family") or doc.get("family")
            doc["valid_to"] = row.get("valid_to")

    def _apply_edition_policy(self, rows, family=None, year=None, include_superseded=False,
                              include_expired=False, limit=None) -> List[Dict[str, Any]]:
        today = date.today().isoformat()
        facts = []
        for row in rows:
            status = str(row.get("edition_status") or "unknown")
            valid_to = row.get("valid_to")
            if valid_to and str(valid_to) < today:
                status = "expired"
            row["edition_status"] = status    # expired is derived from valid_to, and callers must see it
            facts.append({"row": row, "family": row.get("family") or f"doc:{row.get('doc_id')}",
                          "year": row.get("year"), "status": status})

        if family:
            facts = [f for f in facts if f["family"] == family]
        if year is not None:
            facts = [f for f in facts if f["year"] == int(year)]
            include_superseded = True          # someone asking for a year means that year, old or not

        if not include_expired:
            alive = [f for f in facts if f["status"] != "expired"]
            facts = alive or facts             # all expired: keep them, the warning explains

        if not include_superseded:
            chosen = []
            by_family = {}
            for f in facts:
                by_family.setdefault(f["family"], []).append(f)
            for group in by_family.values():
                fine = [f for f in group if f["status"] in ("current", "unknown", "draft")]
                if fine:
                    newest = max((f["year"] or 0) for f in fine)
                    chosen.extend(f for f in fine if (f["year"] or 0) == newest)
                else:
                    newest = max((f["year"] or 0) for f in group)
                    chosen.extend(f for f in group if (f["year"] or 0) == newest)
            keep = {id(f["row"]) for f in chosen}
            facts = [f for f in facts if id(f["row"]) in keep]

        keep = {id(f["row"]) for f in facts}
        out = []
        for row in rows:
            if id(row) not in keep:
                continue
            row["year"] = row.get("year")
            row["family"] = row.get("family")
            row["edition_label"] = editions.edition_label(row.get("year"),
                                                           str(row.get("edition_status") or "unknown"))
            out.append(row)
        return out[:limit] if limit else out

    # ── chunk / document access ─────────────────
    def _chunk(self, chunk_id: int) -> Dict[str, Any]:
        st = self._state
        info = st.docs.info(chunk_id)
        pages = st.docs.page_range(chunk_id) or [None, None]
        return {"id": chunk_id, "text": st.data[chunk_id], "title": info["title"],
                "category": info["category"], "doc_id": info["doc_id"],
                "heading": st.docs.heading(chunk_id), "section": st.docs.section(chunk_id),
                "page_from": pages[0], "page_to": pages[1],
                "year": info.get("year"), "edition_status": info.get("edition_status") or "unknown",
                "family": info.get("family"), "valid_to": info.get("valid_to"),
                "edition_label": editions.edition_label(info.get("year"),
                                                        str(info.get("edition_status") or "unknown"))}

    def get_chunk(self, chunk_id: int) -> Optional[Dict[str, Any]]:
        st = self._ensure_loaded()
        return self._chunk(chunk_id) if isinstance(chunk_id, int) and 0 <= chunk_id < len(st.data) else None

    def neighbors(self, chunk_id: int, before: int = 1, after: int = 1) -> List[Dict[str, Any]]:
        st = self._ensure_loaded()
        return [self._chunk(i) for i in st.docs.neighbor_ids(chunk_id, before, after)]

    def list_documents(self) -> List[Dict[str, Any]]:
        return self._ensure_loaded().docs.list_documents()

    def resolve_document(self, doc_id=None, title=None) -> Optional[Dict[str, Any]]:
        st = self._ensure_loaded()
        index = st.docs.document_index(doc_id, title)
        if index is None:
            return None
        doc = dict(st.docs.documents[index])
        doc["chunks"] = len(st.docs.chunk_ids(index))
        return doc

    def outline(self, doc_id=None, title=None) -> List[Dict[str, Any]]:
        """Table of contents of one document: [{level, title, page, section}].

        Uses the toc recorded at ingest (parser bookmarks/headings, with the section each entry
        starts); documents indexed before structure-aware chunking fall back to the headings
        stored on the chunks.
        """
        st = self._ensure_loaded()
        index = st.docs.document_index(doc_id, title)
        if index is None:
            return []
        doc = st.docs.documents[index]
        stored = ((st.meta or {}).get("documents") or {}).get(doc.get("title") or "") or {}
        toc = list(stored.get("toc") or [])
        if toc:
            return toc
        out, seen = [], set()
        for chunk_id in st.docs.chunk_ids(index):
            section, heading = st.docs.section(chunk_id), st.docs.heading(chunk_id)
            if section is None or not heading or section in seen:
                continue
            seen.add(section)
            pages = st.docs.page_range(chunk_id) or [None, None]
            out.append({"level": 0, "title": heading.split(" > ")[-1], "page": pages[0],
                        "section": section})
        return out

    def section_chunks(self, doc_id=None, title=None, section_id=None, offset: int = 0,
                       limit: int = 6) -> List[Dict[str, Any]]:
        """Read one section of one document, a few chunks at a time."""
        st = self._ensure_loaded()
        index = st.docs.document_index(doc_id, title)
        if index is None or section_id is None:
            return []
        ids = st.docs.chunks_of_section(index, int(section_id))
        start = max(0, int(offset))
        return [self._chunk(i) for i in ids[start:start + max(1, int(limit))]]
