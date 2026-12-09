"""`bookmind doctor` — one screen that says what is ready and what is missing.

It never raises for a fresh install: no index, no database and no provider are
all reported as plain lines, because that is the state someone runs it in.
"""
import os

from bookmind import config
from bookmind.platform import paths

OK = "✓"
NO = "·"
BAD = "✗"


def _say(mark: str, text: str) -> None:
    print(f"{mark} {text}")


def _home_section() -> None:
    home = paths.home()
    print(f"โฟลเดอร์ข้อมูล: {home}")
    for label, folder in (("data", paths.data_dir()), ("storage", paths.storage_dir())):
        _say(OK if folder.is_dir() else NO, f"{label}: {folder}" + ("" if folder.is_dir() else " (ยังไม่มี)"))
    if os.environ.get("BOOKMIND_HOME"):
        print(f"   (มาจาก BOOKMIND_HOME={os.environ['BOOKMIND_HOME']})")
    print()


def _db_section() -> bool:
    from bookmind.platform.db import db

    db_path = os.path.join(config.DATA_DIR, "bookmind.db")
    if not os.path.exists(db_path):
        _say(NO, f"ฐานข้อมูล: {db_path} (จะถูกสร้างเมื่อใช้งานครั้งแรก)")
        return True
    try:
        docs = db.get_all_documents()
        chats = db.get_chats()
    except Exception as e:  # noqa: BLE001 - doctor reports, it does not crash
        _say(BAD, f"ฐานข้อมูลเปิดไม่ได้: {type(e).__name__}: {e}")
        return False
    _say(OK, f"ฐานข้อมูล: {db_path}")
    _say(OK, f"   เอกสาร {len(docs)} รายการ · บทสนทนา {len(chats)} รายการ")
    return True


def _index_section() -> None:
    from bookmind.rag.index_meta import IndexPaths, read_meta

    paths_ = IndexPaths(config.STORAGE_DIR, config.INDEX_NAME)
    if not os.path.exists(paths_.store):
        _say(NO, f"index: ยังไม่มี ({paths_.storage_dir}) — สร้างด้วย `bookmind index`")
        return
    meta = read_meta(paths_) or {}
    store = (meta.get("store") or {})
    emb = (meta.get("embedding") or {}).get("model", "?")
    keyword = (meta.get("keyword") or {})
    kw = keyword.get("retriever") or "?"
    if keyword.get("tokenizer"):
        kw += f" ({keyword['tokenizer']})"
    _say(OK, f"index: {meta.get('chunks', '?')} chunks · embedder {emb} · keyword {kw}")
    _say(OK, f"   store: {store.get('kind', '?')} · collection {store.get('collection', '-')}")


def _models_section() -> None:
    print(f"   embedding ที่ตั้งไว้: {config.MODEL_EMBEDDING}")
    print(f"   reranker ที่ตั้งไว้:  {config.MODEL_RERANKER}")
    print(f"   chunk {config.CHUNK_SIZE}/{config.CHUNK_OVERLAP} · top_k {config.TOP_K_RETRIEVAL}→{config.TOP_K_DISPLAY}")


def _provider_section() -> None:
    try:
        from bookmind.platform.db import db

        rows = db.list_provider_rows()
    except Exception as e:  # noqa: BLE001
        _say(NO, f"provider: อ่านไม่ได้ ({type(e).__name__})")
        return
    enabled = [r for r in rows if r.get("enabled")]
    current = db.get_setting("gen_provider") or os.getenv("DEFAULT_PROVIDER", "llamacpp")
    _say(OK if enabled else NO, f"ผู้ให้บริการ: เปิดใช้ {len(enabled)}/{len(rows)} · ตัวตอบตอนนี้ {current}")


def run(args) -> int:
    try:
        _home_section()
    except RuntimeError as e:
        _say(BAD, str(e))
        return 1
    ok = _db_section()
    if ok:
        _index_section()
        _models_section()
        _provider_section()
    return 0 if ok else 1
