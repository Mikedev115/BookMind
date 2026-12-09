"""
Keyword retriever slot. Built-in adapter: BM25 (rank_bm25) with a pluggable tokenizer.

Settings (config / DB):  keyword_retriever=bm25, bm25_variant=okapi|plus|l, bm25_k1, bm25_b,
keyword_tokenizer=thai-newmm|char-ngram|simple.

The state saved on disk is only the tokenized corpus, so changing variant/k1/b costs nothing
and changing the tokenizer re-tokenizes from the chunk text (cheap, no embeddings involved).
"""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from bookmind.rag.registry import get_tokenizer, register_keyword_retriever

_VARIANTS = ("okapi", "plus", "l")


class BM25Retriever:
    name = "bm25"

    def __init__(self, variant: str = None, k1: float = None, b: float = None, tokenizer: str = None):
        from bookmind import config
        variant = (variant or config.BM25_VARIANT or "okapi").lower()
        if variant not in _VARIANTS:
            raise ValueError(f"bm25_variant must be one of {_VARIANTS}, got '{variant}'")
        self.variant = variant
        self.k1 = float(config.BM25_K1 if k1 is None else k1)
        self.b = float(config.BM25_B if b is None else b)
        self.tokenizer_name, self._tokenize = get_tokenizer(tokenizer)
        self._tokens: List[List[str]] = []
        self._bm25 = None

    # ── interface ──────────────────────────────
    def describe(self) -> Dict[str, Any]:
        return {"retriever": self.name, "tokenizer": self.tokenizer_name,
                "params": {"variant": self.variant, "k1": self.k1, "b": self.b}}

    def fit(self, texts: List[str]) -> None:
        self._tokens = [self._tokenize(t) for t in texts]
        self._rebuild()

    def add(self, texts: List[str]) -> None:
        self._tokens.extend(self._tokenize(t) for t in texts)
        self._rebuild()

    def search(self, query: str, top_k: int) -> Dict[int, float]:
        if self._bm25 is None:
            return {}
        q = self._tokenize(query)
        if not q:
            return {}
        scores = self._bm25.get_scores(q)
        order = np.argsort(scores)[::-1][:top_k]
        return {int(i): float(scores[i]) for i in order if scores[i] > 0}

    def export_state(self) -> Any:
        return {"tokenizer": self.tokenizer_name, "tokens": self._tokens}

    def load_state(self, state: Any) -> bool:
        if not isinstance(state, dict) or state.get("tokenizer") != self.tokenizer_name:
            return False
        self._tokens = state["tokens"]
        self._rebuild()
        return True

    # ── internals ──────────────────────────────
    def _rebuild(self):
        if not any(self._tokens):
            self._bm25 = None
            return
        import rank_bm25
        cls = {"okapi": rank_bm25.BM25Okapi, "plus": rank_bm25.BM25Plus, "l": rank_bm25.BM25L}[self.variant]
        self._bm25 = cls(self._tokens, k1=self.k1, b=self.b)


register_keyword_retriever("bm25", BM25Retriever)
