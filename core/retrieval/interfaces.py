"""
Slot interfaces of the RAG layer. A new model/algorithm = one class implementing one of
these + one register_* call in registry.py. Nothing else in the codebase names a model.

Contract common to all adapters: constructing an object must be cheap. Heavy resources
(weights) are loaded lazily on first use, so importing/constructing never loads a model.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Protocol, runtime_checkable

import numpy as np

# A tokenizer turns text into keyword-retrieval tokens (same function for docs and queries).
Tokenizer = Callable[[str], List[str]]


@runtime_checkable
class Embedder(Protocol):
    name: str                                   # configured model name (recorded in index meta)

    def describe(self) -> Dict[str, Any]:
        """Load-free description recorded in index meta: model, family, document_format, query_format."""

    @property
    def dimension(self) -> int:
        """Embedding dimension (may load the model)."""

    def embed_queries(self, texts: List[str]) -> np.ndarray:
        """float32 (n, dim), L2-normalised (inner product == cosine)."""

    def embed_documents(self, texts: List[str], batch_size: Optional[int] = None,
                        show_progress: bool = False) -> np.ndarray:
        """float32 (n, dim), L2-normalised."""


@runtime_checkable
class Reranker(Protocol):
    name: str

    def score(self, query: str, documents: List[str]) -> List[float]:
        """Relevance of each document to the query, ALWAYS in 0..1 (so thresholds keep one meaning)."""


@runtime_checkable
class KeywordRetriever(Protocol):
    name: str

    def describe(self) -> Dict[str, Any]:
        """Settings that define the keyword index: {'retriever', 'tokenizer', 'params': {...}}."""

    def fit(self, texts: List[str]) -> None: ...
    def add(self, texts: List[str]) -> None: ...

    def search(self, query: str, top_k: int) -> Dict[int, float]:
        """{chunk index: score}; only positive matches."""

    def export_state(self) -> Any:
        """Picklable state saved next to the index (derived data; rebuildable from chunk text)."""

    def load_state(self, state: Any) -> bool:
        """Restore from export_state(); False if the state is incompatible (caller then fit()s)."""
