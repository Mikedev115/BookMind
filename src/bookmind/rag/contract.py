"""The one contract the retrieval side offers — and the only thing callers may depend on.

Two implementations, one shape:

* `bookmind.rag.service.RAGSearcher` — in-process, owns the store (the service).
* `bookmind.api.search_http.RemoteSearcher` — the same methods over `/v1` (CLI, MCP).

The agent's tools, the CLI and the MCP server speak this and nothing else, which is
what lets an external agent use the library without running BookMind's agent.

The stable key is `chunk_id`: the integer id of a passage in the library. It never
changes between runs (it is renumbered only when a document is added to or removed
from the index), so it can be handed to another process. The `[n]` numbers a BookMind
answer cites are a *session* convention and are not part of this contract.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Protocol, runtime_checkable


@runtime_checkable
class Searcher(Protocol):
    """Read-only access to the library. Never touches an LLM."""

    def load_index(self, storage_dir: str = None, index_name: str = None) -> None:
        """Raise FileNotFoundError when no index exists, IndexMismatchError when the
        index was built with another embedding setup."""

    def reload_index(self) -> bool:
        """Pick up an index that changed on disk; False when the old one stays active."""

    @property
    def data(self) -> List[str]:
        """Chunk texts, indexed by chunk id."""

    def search(self, query: str, top_k: int = None, **filters) -> List[tuple]:
        """[(text, score)] — the legacy shape."""

    def search_detailed(self, query: str, top_k: int = None, titles=None, categories=None,
                        doc_ids=None) -> List[Dict[str, Any]]:
        """[{"id", "text", "score", "title", "category", "doc_id", "heading", "section",
        "page_from", "page_to"}] — `id` is the chunk_id."""

    def get_chunk(self, chunk_id: int) -> Optional[Dict[str, Any]]:
        """One passage by chunk id, or None."""

    def neighbors(self, chunk_id: int, before: int = 1, after: int = 1) -> List[Dict[str, Any]]:
        """Passages around one chunk, from the same document, in order."""

    def list_documents(self) -> List[Dict[str, Any]]:
        """[{"title", "category", "chunks", "first_id", "doc_id"}]"""

    def resolve_document(self, doc_id=None, title=None) -> Optional[Dict[str, Any]]:
        """A document by id, or by a part of its title."""

    def outline(self, doc_id=None, title=None) -> List[Dict[str, Any]]:
        """[{"level", "title", "page", "section"}] — the table of contents."""

    def section_chunks(self, doc_id=None, title=None, section_id=None, offset: int = 0,
                       limit: int = 6) -> List[Dict[str, Any]]:
        """One section, a few passages at a time."""
