"""Qdrant is the vector store of the library.

Two modes, one code path:

* **local** (default) — `QdrantClient(path=<storage>/qdrant)`: an embedded store with
  no server and no container. It takes an exclusive lock on the folder, so one process
  owns it at a time; a second process gets `StoreLocked` with a message telling the
  person what to do (qdrant-client issue #765).
* **server** — `QDRANT_URL` is set: the same calls go over the network, and any number
  of processes can share the library.

The collection name carries the embedding model and its dimension
(`rag_system_qwen_qwen3_embedding_0_6b_1024`), because vectors of different models can
never be compared: pointing BookMind at another embedder must build another
collection, not append to the old one. `check_embedding_compat` still guards the
meta file, so an index whose collection is missing or half-built fails loudly.

Every point carries the chunk text and its document in the payload, and the point id
is the chunk id the rest of BookMind already uses (`rag/index_meta.ChunkDocs`). The
sidecar files stay where they were — the keyword index, the chunk→document map and
the meta — so this change swaps the vectors, not the retrieval semantics.
"""
from __future__ import annotations

import atexit
import json
import os
import re
import threading
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from bookmind.rag.index_meta import IndexPaths, atomic_write

BATCH = 256
SCROLL_PAGE = 512


class StoreLocked(RuntimeError):
    """The Qdrant folder is held by another process (local mode is single-owner)."""


def _slug(text: Any, limit: int = 48) -> str:
    out = re.sub(r"[^a-z0-9]+", "_", str(text or "").lower()).strip("_")
    return out[:limit] or "index"


def collection_name(index_name: str, model: str, dim: int) -> str:
    """A collection that cannot silently mix vectors from two embedding models."""
    return f"{_slug(index_name, 24)}_{_slug(model, 48)}_{int(dim)}"


# ── one client per store folder ──────────────────────────────────────────────
# Local mode holds a file lock; two QdrantClient objects on the same folder fail even
# inside one process. Everything in this process shares the client below.
_CLIENTS: Dict[str, Any] = {}
_CLIENTS_LOCK = threading.Lock()


def _client_for(where: str):
    from qdrant_client import QdrantClient

    with _CLIENTS_LOCK:
        client = _CLIENTS.get(where)
        if client is not None:
            return client
        try:
            if where.startswith(("http://", "https://")):
                client = QdrantClient(url=where)
            else:
                os.makedirs(where, exist_ok=True)
                client = QdrantClient(path=where)
        except Exception as e:  # noqa: BLE001 - portalocker raises RuntimeError with the path in it
            if "already accessed" in str(e).lower():
                raise StoreLocked(
                    f"โฟลเดอร์ index ถูกโปรเซสอื่นถืออยู่ ({where}) — Qdrant local mode เปิดได้ทีละโปรเซส\n"
                    "ถ้า `bookmind serve` เปิดอยู่ ให้ใช้ `--via http://127.0.0.1:<พอร์ตของ serve>` "
                    "หรือปิด service ก่อน"
                ) from e
            raise
        _CLIENTS[where] = client
        return client


def forget_client(where: str) -> None:
    """Release the folder (tests delete their storage; a real delete has nothing left to hold)."""
    with _CLIENTS_LOCK:
        client = _CLIENTS.pop(where, None)
    if client is not None:
        try:
            client.close()
        except Exception:  # noqa: BLE001 - closing a store that is already gone is not an error
            pass


def _close_all_at_exit() -> None:
    # Without this the client's __del__ runs while Python is tearing down and prints
    # "ImportError: sys.meta_path is None" after an otherwise successful command.
    for where in list(_CLIENTS):
        forget_client(where)


atexit.register(_close_all_at_exit)


def _scroll_all(client, collection: str, with_vectors: bool) -> List[Any]:
    out: List[Any] = []
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=collection, limit=SCROLL_PAGE, offset=offset,
            with_payload=True, with_vectors=with_vectors,
        )
        out.extend(points)
        if offset is None:
            return out


class QdrantStore:
    """The dense side of retrieval: vectors plus the payload each chunk carries."""

    def __init__(self, paths: IndexPaths, url: Optional[str] = None):
        self.paths = paths
        self.url = (url if url is not None else os.environ.get("QDRANT_URL", "")).strip()
        self.where = self.url or os.path.join(paths.storage_dir, "qdrant")
        self._marker: Optional[Dict[str, Any]] = None

    # ── marker (which collection this index lives in) ──
    @property
    def marker(self) -> Optional[Dict[str, Any]]:
        if self._marker is None:
            try:
                with open(self.paths.store, "r", encoding="utf-8") as f:
                    self._marker = json.load(f)
            except FileNotFoundError:
                return None
        return self._marker

    def write_marker(self, collection: str, dim: int) -> None:
        payload = {"kind": "qdrant", "collection": collection, "dimension": int(dim),
                   "mode": "server" if self.url else "local"}
        atomic_write(self.paths.store, lambda f: json.dump(payload, f, ensure_ascii=False, indent=2), mode="w")
        self._marker = payload

    @property
    def collection(self) -> str:
        marker = self.marker or {}
        return str(marker.get("collection") or "")

    @property
    def exists(self) -> bool:
        return bool(self.marker) and bool(self.collection)

    # ── client + collection ──
    @property
    def client(self):
        return _client_for(self.where)

    def _collection_exists(self, name: str) -> bool:
        try:
            return bool(self.client.collection_exists(name))
        except AttributeError:  # older client: list instead
            return name in [c.name for c in self.client.get_collections().collections]

    def open(self) -> str:
        """Name of the live collection; FileNotFoundError when there is no index."""
        name = self.collection
        if not name or not self._collection_exists(name):
            raise FileNotFoundError(
                f"No index at {self.paths.storage_dir} (collection {name or '-'}). Build one first (`bookmind index`)."
            )
        return name

    @property
    def dimension(self) -> int:
        info = self.client.get_collection(self.open())
        vectors = info.config.params.vectors
        size = getattr(vectors, "size", None)
        if size is None:  # named-vector config: this store only ever writes the default one
            raise RuntimeError("collection นี้ใช้ named vectors — BookMind เขียนแบบ default vector เท่านั้น")
        return int(size)

    def count(self) -> int:
        return int(self.client.count(self.open(), exact=True).count)

    # ── writing ──
    def recreate(self, vectors: np.ndarray, payloads: List[Dict[str, Any]], index_name: str,
                 model: str) -> str:
        """Replace the collection with exactly these vectors (ids 0..n-1)."""
        from qdrant_client import models

        dim = int(vectors.shape[1])
        name = collection_name(index_name, model, dim)
        if self._collection_exists(name):
            self.client.delete_collection(name)
        self.client.create_collection(
            name,
            vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
        )
        self.append(vectors, payloads, name=name, start=0)
        self.write_marker(name, dim)
        return name

    def append(self, vectors: np.ndarray, payloads: List[Dict[str, Any]], name: Optional[str] = None,
               start: int = 0) -> None:
        from qdrant_client import models

        name = name or self.open()
        for offset in range(0, len(payloads), BATCH):
            chunk = payloads[offset:offset + BATCH]
            points = [
                models.PointStruct(id=start + offset + i, vector=vectors[offset + i].tolist(), payload=p)
                for i, p in enumerate(chunk)
            ]
            self.client.upsert(collection_name=name, points=points)

    def drop(self) -> None:
        name = self.collection
        if name and self._collection_exists(name):
            self.client.delete_collection(name)
        for path in (self.paths.store,):
            if os.path.exists(path):
                os.remove(path)
        self._marker = None
        if not self.url:
            forget_client(self.where)

    # ── reading ──
    def texts(self) -> List[str]:
        """Chunk texts ordered by chunk id — the list the pipeline indexes by id."""
        name = self.open()
        points = _scroll_all(self.client, name, with_vectors=False)
        points.sort(key=lambda p: int(p.id))
        return [str((p.payload or {}).get("text") or "") for p in points]

    def all_vectors(self) -> Tuple[List[int], np.ndarray]:
        name = self.open()
        points = _scroll_all(self.client, name, with_vectors=True)
        points.sort(key=lambda p: int(p.id))
        ids = [int(p.id) for p in points]
        if not points:
            return [], np.zeros((0, self.dimension), dtype="float32")
        vectors = np.asarray([p.vector for p in points], dtype="float32")
        return ids, vectors

    def search(self, embedder, query: str, top_k: int) -> Dict[int, float]:
        name = self.open()
        total = self.client.count(name, exact=True).count
        if not total:
            return {}
        q = embedder.embed_queries([query])[0].tolist()
        hits = self.client.query_points(collection_name=name, query=q, limit=min(top_k, total),
                                        with_payload=False).points
        return {int(h.id): float(h.score) for h in hits}
