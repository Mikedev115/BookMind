"""
Reranker slot. Built-in adapter: sentence-transformers CrossEncoder (works with BGE rerankers,
Qwen3-Reranker, ms-marco, ... by model name alone). Scores are always squashed to 0..1 with a
Sigmoid so RELEVANCE_THRESHOLD and RERANK_SCORE_GAP mean the same whichever model is used.
"""
from __future__ import annotations

import logging
from typing import Any, List, Optional, Tuple

import numpy as np

from bookmind.rag.registry import register_reranker

log = logging.getLogger(__name__)


def should_rerank(merged_scores: dict, gap_threshold: float = None) -> Tuple[bool, float]:
    """
    Adaptive reranking: if the top-1 hybrid score is clearly ahead of top-2 the cross-encoder
    pass is skipped. Returns (rerank?, gap).
    """
    if gap_threshold is None:
        from bookmind import config
        gap_threshold = config.RERANK_SCORE_GAP
    if len(merged_scores) < 2:
        return False, 1.0
    top = sorted(merged_scores.values(), reverse=True)
    gap = top[0] - top[1]
    return gap <= gap_threshold, gap


class CrossEncoderReranker:
    """Cheap to construct; the model is loaded on first score(). `model=` injects one (tests)."""

    def __init__(self, model_name: str = None, model: Any = None, max_length: Optional[int] = None):
        from bookmind import config
        self.name = model_name or config.MODEL_RERANKER
        self.max_length = int(max_length or config.RERANKER_MAX_LENGTH)
        self._batch_size = 16
        self._model = model
        self.device: Optional[str] = None

    def score(self, query: str, documents: List[str]) -> List[float]:
        if not documents:
            return []
        m = self._load()
        import torch
        raw = m.predict([[query, d] for d in documents], batch_size=self._batch_size,
                        activation_fn=torch.nn.Sigmoid(), show_progress_bar=False)
        arr = np.asarray(raw, dtype="float32")
        if arr.ndim == 2:            # multi-label head: use the last column as 'relevant'
            arr = arr[:, -1]
        return [float(x) for x in arr]

    def _load(self):
        if self._model is not None:
            return self._model
        import torch
        from sentence_transformers import CrossEncoder
        from bookmind import config

        path = config.resolve_model_path(self.name)
        device = config.pick_device()
        while True:
            dtype = torch.float16 if device == "cuda" else torch.float32
            try:
                model = CrossEncoder(path, device=device, max_length=self.max_length,
                                     model_kwargs={"dtype": dtype})
                break
            except torch.cuda.OutOfMemoryError:
                if device == "cpu":
                    raise
                log.warning("reranker '%s' does not fit on the GPU; using CPU", self.name)
                torch.cuda.empty_cache()
                device = "cpu"
        self.device = device
        self._model = model
        log.info("reranker '%s' loaded on %s (max_length=%s)", self.name, device, self.max_length)
        return model


register_reranker("cross-encoder", CrossEncoderReranker)
