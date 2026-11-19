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
from typing import Any, Dict, List, Optional, Tuple

import config
from core.retrieval.base_search import DenseSearcher, hybrid_merge
from core.retrieval.index_meta import (
    ChunkDocs, IndexPaths, atomic_write, check_embedding_compat, read_docs, read_meta, write_meta,
)
from core.retrieval.registry import create_embedder, create_keyword_retriever, create_reranker
from core.retrieval.reranker import should_rerank

log = logging.getLogger(__name__)


@dataclass
class _State:
    dense: DenseSearcher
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
            if not os.path.exists(paths.faiss):
                raise FileNotFoundError(f"No index at {paths.faiss}. Build one first (python build_index.py).")
            self._sync_models()

            dense = DenseSearcher()
            dense.load_index(paths.faiss)
            meta = read_meta(paths)
            check_embedding_compat(meta, self._embedder.describe(), dense.dimension)

            with open(paths.data, "rb") as f:
                data = pickle.load(f)
            docs = read_docs(paths)
            docs.pad_to(len(data))

            keyword = self._load_keyword(paths, data, meta)
            self._state = _State(dense, data, docs, keyword, meta)
            log.info("Index ready: %d chunks, embedding=%s, keyword=%s",
                     len(data), meta["embedding"].get("model"), meta["keyword"])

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
    def _search_ids(self, query: str, top_k: int) -> List[Tuple[int, float]]:
        st = self._ensure_loaded()
        with self._lock:
            dense = st.dense.search(self._embedder, query, top_k)
            kw = st.keyword.search(query, top_k)
            merged = hybrid_merge(dense, kw)
            ranked = sorted(merged, key=merged.get, reverse=True)[:top_k]
            if not ranked:
                return []
            need, gap = should_rerank(merged)
            if need:
                log.info("rerank (gap=%.3f <= %s)", gap, config.RERANK_SCORE_GAP)
                scores = self._reranker.score(query, [st.data[i] for i in ranked])
                pairs = sorted(zip(ranked, scores), key=lambda x: x[1], reverse=True)
            else:
                log.info("skip rerank (gap=%.3f > %s)", gap, config.RERANK_SCORE_GAP)
                pairs = [(i, merged[i]) for i in ranked]
        thr = config.RELEVANCE_THRESHOLD
        return [(i, float(s)) for i, s in pairs if s >= thr][:top_k]

    def search(self, query: str, top_k: int = None, context_budget: int = None) -> List[Tuple[str, float]]:
        """Legacy shape: [(chunk text, score)]. context_budget is accepted and ignored."""
        top_k = top_k or config.TOP_K_RETRIEVAL
        data = self._ensure_loaded().data
        return [(data[i], s) for i, s in self._search_ids(query, top_k)]

    def search_detailed(self, query: str, top_k: int = None) -> List[Dict[str, Any]]:
        top_k = top_k or config.TOP_K_RETRIEVAL
        return [{**self._chunk(i), "score": s} for i, s in self._search_ids(query, top_k)]

    # ── chunk / document access ─────────────────
    def _chunk(self, chunk_id: int) -> Dict[str, Any]:
        st = self._state
        info = st.docs.info(chunk_id)
        return {"id": chunk_id, "text": st.data[chunk_id], "title": info["title"],
                "category": info["category"], "doc_id": info["doc_id"]}

    def get_chunk(self, chunk_id: int) -> Optional[Dict[str, Any]]:
        st = self._ensure_loaded()
        return self._chunk(chunk_id) if isinstance(chunk_id, int) and 0 <= chunk_id < len(st.data) else None

    def neighbors(self, chunk_id: int, before: int = 1, after: int = 1) -> List[Dict[str, Any]]:
        st = self._ensure_loaded()
        return [self._chunk(i) for i in st.docs.neighbor_ids(chunk_id, before, after)]

    def list_documents(self) -> List[Dict[str, Any]]:
        return self._ensure_loaded().docs.list_documents()
