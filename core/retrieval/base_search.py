"""
Base search pieces: dense (FAISS) lookup and hybrid score merging.
Keyword search lives in keyword.py (pluggable slot).
"""
from __future__ import annotations

from typing import Dict

import faiss

import config


class DenseSearcher:
    """FAISS inner-product index over L2-normalised vectors. The embedder is passed per call."""

    def __init__(self):
        self.index = None

    def load_index(self, index_path: str):
        self.index = faiss.read_index(index_path)

    @property
    def dimension(self) -> int:
        return int(self.index.d)

    def search(self, embedder, query: str, top_k: int) -> Dict[int, float]:
        if self.index is None or self.index.ntotal == 0:
            return {}
        q = embedder.embed_queries([query])
        scores, indices = self.index.search(q, min(top_k, self.index.ntotal))
        return {int(i): float(s) for s, i in zip(scores[0], indices[0]) if i != -1}


def normalize_scores(score_dict: Dict[int, float]) -> Dict[int, float]:
    """Min-max normalise to 0..1."""
    if not score_dict:
        return {}
    lo, hi = min(score_dict.values()), max(score_dict.values())
    if hi == lo:
        return {k: 1.0 for k in score_dict}
    return {k: (v - lo) / (hi - lo) for k, v in score_dict.items()}


def hybrid_merge(dense_scores: Dict[int, float], keyword_scores: Dict[int, float]) -> Dict[int, float]:
    """Weighted sum of normalised dense and keyword scores (HYBRID_DENSE_WEIGHT / HYBRID_BM25_WEIGHT)."""
    dense_n, kw_n = normalize_scores(dense_scores), normalize_scores(keyword_scores)
    w_d, w_k = config.HYBRID_DENSE_WEIGHT, config.HYBRID_BM25_WEIGHT
    return {i: w_d * dense_n.get(i, 0.0) + w_k * kw_n.get(i, 0.0) for i in set(dense_n) | set(kw_n)}


def hybrid_merge_rrf(dense_scores: Dict[int, float], keyword_scores: Dict[int, float],
                     k: int = 60) -> Dict[int, float]:
    """Reciprocal rank fusion: sum of 1/(k + rank), rank starting at 1.

    Only the ORDER of each list matters, so a cosine score and a BM25 score add up without
    pretending their scales are comparable (which is what min-max weighting does).
    """
    k = max(1, int(k or 60))
    out: Dict[int, float] = {}
    for scores in (dense_scores, keyword_scores):
        for rank, chunk_id in enumerate(sorted(scores, key=scores.get, reverse=True)[:1000], start=1):
            out[chunk_id] = out.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return out
