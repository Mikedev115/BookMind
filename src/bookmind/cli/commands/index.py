"""`bookmind index` — build or rebuild the library's index.

The rebuild reads documents through the ingest layer and writes vectors into Qdrant
(rag/stores/qdrant.py). Parsed text is cached under storage/parse_cache, so a rebuild
after a settings change does not re-parse the PDFs.
"""
import os

from bookmind import config


def _drop(paths) -> None:
    """Remove an existing index completely: the collection, the marker and the sidecars."""
    from bookmind.rag.stores.qdrant import QdrantStore

    QdrantStore(paths).drop()
    for path in (paths.keyword, paths.docs, paths.meta):
        if os.path.exists(path):
            os.remove(path)


def run(args) -> int:
    from bookmind.rag.creator import RAGCreator
    from bookmind.rag.index_meta import IndexPaths
    from bookmind.rag.stores.qdrant import StoreLocked

    if getattr(args, "via", None):
        return _via(args)

    paths = IndexPaths(config.STORAGE_DIR, config.INDEX_NAME)
    source = getattr(args, "source", None) or os.path.join(config.DATA_DIR, "uploads")
    force = bool(getattr(args, "force", False))

    if os.path.exists(paths.store) and not force:
        print(f"มี index อยู่แล้วที่ {paths.storage_dir} — ใช้ --force เพื่อสร้างใหม่")
        return 0
    if not os.path.isdir(source):
        print(f"ไม่พบโฟลเดอร์เอกสาร: {source}")
        return 1

    print(f"embedding: {config.MODEL_EMBEDDING}")
    print(f"keyword:   {config.KEYWORD_RETRIEVER} ({config.KEYWORD_TOKENIZER})")
    print(f"source:    {source}")
    try:
        if force:
            _drop(paths)
        ok = RAGCreator().build_and_save(source_path=source, register=True)
    except StoreLocked as e:
        print(str(e))
        return 1
    print("สร้าง index แล้ว" if ok else "ไม่มีอะไรให้ทำ index (ไม่พบไฟล์ที่รองรับ หรือไฟล์ไม่มีข้อความ)")
    return 0 if ok else 1


def _via(args) -> int:
    """Ask the running service to rebuild — it owns the store, so it is the only writer."""
    from bookmind.cli import common

    url = (getattr(args, "via", None) or "").rstrip("/")
    if not url.lower().startswith(("http://", "https://")):
        print(f"--via ต้องเป็น http:// หรือ https:// (ได้ {url!r})")
        return 2
    if not common.healthy(url):
        print(f"ต่อ service ที่ {url} ไม่ได้ — เปิด `bookmind serve` ก่อน หรือไม่ต้องใช้ --via")
        return 1
    body = {"force": bool(getattr(args, "force", False)), "source": getattr(args, "source", None)}
    try:
        result = common.post_json(url + "/v1/admin/index", body, timeout=3600)
    except Exception as e:  # noqa: BLE001 - the person reads one plain line
        print(f"service ตอบไม่สำเร็จ: {type(e).__name__}: {e}")
        return 1
    print(result.get("message") or result)
    return 0 if result.get("ok") else 1
