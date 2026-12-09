"""A Searcher that lives on the other side of HTTP — the same methods, the same shapes.

This is what makes the library usable without running BookMind's agent: the CLI and the
MCP server point at a running `bookmind serve` and speak `rag/contract.py` over `/v1`.
One process owns the Qdrant store; every other process asks it.

Only the read side is here. `data` (the whole text list) stays in the owner process —
nothing outside needs every chunk in memory, and shipping it on each call would cost
more than the query.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional


class RemoteError(RuntimeError):
    """The service answered with an error the caller can read."""


class RemoteSearcher:
    """Implements `rag.contract.Searcher` against `bookmind.api.routes.external`."""

    def __init__(self, url: str, timeout: float = 60.0):
        self.url = url.rstrip("/")
        self.timeout = timeout

    # ── plumbing ──
    def _get(self, path: str, params: Dict[str, Any] = None) -> Dict[str, Any]:
        query = ("?" + urllib.parse.urlencode(params)) if params else ""
        return self._open(self.url + path + query)

    def _post(self, path: str, body: Dict[str, Any], timeout: float = None) -> Dict[str, Any]:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(self.url + path, data=data, method="POST")
        req.add_header("Content-Type", "application/json; charset=utf-8")
        return self._open(req, timeout or self.timeout)

    def _open(self, target, timeout: float = None):
        req = target if isinstance(target, urllib.request.Request) else urllib.request.Request(target)
        req.add_header("Accept", "application/json")
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = (json.loads(e.read().decode("utf-8")) or {}).get("detail") or ""
            except Exception:  # noqa: BLE001 - a body that is not JSON is still an error to report
                pass
            raise RemoteError(f"{self.url} ตอบ {e.code}: {detail or e.reason}") from e
        except (urllib.error.URLError, OSError) as e:
            raise RemoteError(f"ต่อ service ที่ {self.url} ไม่ได้ ({getattr(e, 'reason', e)})") from e

    # ── Searcher ──
    def load_index(self, storage_dir: str = None, index_name: str = None) -> None:
        """Nothing to load: the service already owns the index. Fails when it has none."""
        info = self._get("/health")
        if not info.get("index"):
            raise FileNotFoundError(
                f"service ที่ {self.url} ยังไม่มี index — สร้างด้วย `bookmind index --via {self.url}`"
            )

    def reload_index(self) -> bool:
        return bool(self._get("/health").get("index"))

    @property
    def data(self) -> List[str]:
        raise NotImplementedError(
            "ข้อความทุก chunk อยู่ที่ service เท่านั้น — ใช้ search_detailed/get_chunk แทน"
        )

    def search(self, query: str, top_k: int = None, **filters) -> List[tuple]:
        hits = self.search_detailed(query, top_k=top_k, titles=filters.get("titles"),
                                    categories=filters.get("categories"), doc_ids=filters.get("doc_ids"),
                                    year=filters.get("year"),
                                    include_superseded=bool(filters.get("include_superseded")))
        return [(h["text"], h["score"]) for h in hits]

    @staticmethod
    def _in(row: Dict[str, Any]) -> Dict[str, Any]:
        """The wire says `chunk_id`; the in-process Searcher contract says `id`. One place."""
        out = dict(row)
        if "chunk_id" in out:
            out.setdefault("id", out["chunk_id"])
        return out

    def search_detailed(self, query: str, top_k: int = None, titles=None, categories=None,
                        doc_ids=None, family: str = None, year: int = None,
                        include_superseded: bool = False,
                        include_expired: bool = False) -> List[Dict[str, Any]]:
        body: Dict[str, Any] = {"query": query, "k": int(top_k or 8)}
        if titles:
            body["doc"] = titles[0]
        if categories:
            body["category"] = categories[0]
        if doc_ids:
            body["doc_ids"] = list(doc_ids)
        if family:
            body["family"] = family
        if year is not None:
            body["year"] = int(year)
        if include_superseded:
            body["include_superseded"] = True
        if include_expired:
            body["include_expired"] = True
        return [self._in(h) for h in self._post("/v1/search", body)["hits"]]

    def get_chunk(self, chunk_id: int) -> Optional[Dict[str, Any]]:
        try:
            return self._in(self._get(f"/v1/chunks/{int(chunk_id)}")["chunks"][0])
        except (RemoteError, IndexError, KeyError):
            return None

    def neighbors(self, chunk_id: int, before: int = 1, after: int = 1) -> List[Dict[str, Any]]:
        rows = self._get(f"/v1/chunks/{int(chunk_id)}", {"before": before, "after": after})["chunks"]
        return [self._in(c) for c in rows]

    def list_documents(self) -> List[Dict[str, Any]]:
        return self._get("/v1/books")["books"]

    def resolve_document(self, doc_id=None, title=None) -> Optional[Dict[str, Any]]:
        books = self.list_documents()
        for book in books:
            if doc_id is not None and book.get("doc_id") == doc_id:
                return book
            if title and str(title).casefold() in str(book.get("title") or "").casefold():
                return book
        return None

    def outline(self, doc_id=None, title=None) -> List[Dict[str, Any]]:
        params = {}
        if doc_id is not None:
            params["doc_id"] = doc_id
        if title:
            params["title"] = title
        return self._get("/v1/outline", params)["entries"]

    def section_chunks(self, doc_id=None, title=None, section_id=None, offset: int = 0,
                       limit: int = 6) -> List[Dict[str, Any]]:
        params = {"section": section_id, "offset": offset, "limit": limit}
        if doc_id is not None:
            params["doc_id"] = doc_id
        if title:
            params["title"] = title
        return [self._in(c) for c in self._get("/v1/section", params)["chunks"]]
