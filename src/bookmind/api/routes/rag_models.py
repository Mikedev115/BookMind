"""
RAG model routes — what Settings -> "โมเดล RAG" shows.

  GET /api/rag-models   the embedding / reranker model actually in use (and where that value comes from),
                        the model the current index was built with, and the models installed on this machine.

The settings table only holds what the user saved; an unset model silently falls back to env / default.
This route reports the value that is really used so the page never shows an empty box for a working setup.
"""
import os
from typing import Optional

from fastapi import APIRouter

from bookmind import config
from bookmind.rag.index_meta import IndexPaths, read_meta
from bookmind.rag.local_models import scan_local_models

router = APIRouter(prefix="/api", tags=["RAG models"])


@router.get("/tokenize")
def tokenize(text: str = "", tokenizer: Optional[str] = None):
    """ตัวอย่างการตัดคำของ tokenizer ที่ตั้งไว้ — กล่อง “ลองตัดคำ” ในหน้าตั้งค่า BM25

    อ่านค่าจาก DB ทุกครั้ง: เปลี่ยนตัวตัดคำแล้วกดดูตัวอย่างได้ทันทีโดยไม่ต้องบันทึกก่อน
    """
    from bookmind.rag.registry import get_tokenizer

    name, fn = get_tokenizer(tokenizer)
    return {"tokenizer": name, "tokens": fn((text or "")[:2000])}


def _index_info() -> Optional[dict]:
    paths = IndexPaths(config.STORAGE_DIR, config.INDEX_NAME)
    if not os.path.exists(paths.store):
        return None
    meta = read_meta(paths) or {}
    emb = meta.get("embedding") or {}
    return {"embedding_model": emb.get("model"), "dimension": emb.get("dimension"), "chunks": meta.get("chunks")}


@router.get("/rag-models")
def rag_models():
    emb, emb_src = config.resolve_managed_with_source("MODEL_EMBEDDING")
    rer, rer_src = config.resolve_managed_with_source("MODEL_RERANKER")
    dev, dev_src = config.resolve_managed_with_source("RAG_DEVICE")
    parser, parser_src = config.resolve_managed_with_source("PDF_PARSER")
    ocr_engine, ocr_src = config.resolve_managed_with_source("OCR_ENGINE")
    from bookmind.ingest import available_ocrs, available_parsers
    index = _index_info()
    installed = [{k: v for k, v in m.items() if k != "path"} for m in scan_local_models()]   # no filesystem paths over the network
    have = {m["id"] for m in installed}
    return {
        "parsers": available_parsers(),
        "ocrs": available_ocrs(),
        "parser_in_use": {"parser": parser, "source": parser_src},
        "ocr_in_use": {"engine": ocr_engine, "source": ocr_src},
        "embedding": {"model": emb, "source": emb_src, "installed": emb in have or os.path.exists(emb)},
        "reranker": {"model": rer, "source": rer_src, "installed": rer in have or os.path.exists(rer)},
        "device": {"value": dev, "source": dev_src},
        "index": index,
        "index_matches_embedding": (index is None) or index["embedding_model"] == emb,
        "local_models": installed,
    }
