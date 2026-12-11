"""
Central configuration for the RAG layer (paths, RAG models, retrieval tuning).

This file knows nothing about the answering LLM. LLM settings live in
core/llm/** (registry, manager, per-provider clients). The RAG layer has three independently swappable
model slots, each configured here:

    slot              env var              DB setting key       default
    ---------------   ------------------   ------------------   --------------------------
    embedding model   EMBEDDING_MODEL      embedding_model      Qwen/Qwen3-Embedding-0.6B
    reranker model    RERANKER_MODEL       reranker_model       Qwen/Qwen3-Reranker-0.6B
    keyword retriever KEYWORD_RETRIEVER    keyword_retriever    bm25

Resolution order for every setting below: DB setting (Settings page) -> env var -> default.
Values are read lazily on every access, so a change made in Settings applies the next
time the index is (re)loaded; no restart and no code change is needed.
"""
import os
import sqlite3

# ──────────────────────────────────────────────
# Application Server
# ──────────────────────────────────────────────
APP_HOST = "0.0.0.0"
APP_PORT = 8081        # Change this if the port is occupied

# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
# The library lives next to the repository, never next to this file: the package sits in
# src/bookmind/, so a __file__-relative BASE_DIR would create a second, empty library there.
from bookmind.platform.paths import home as _home  # noqa: E402

BASE_DIR = str(_home())
DATA_DIR = os.path.join(BASE_DIR, "data")
STORAGE_DIR = os.path.join(BASE_DIR, "storage")

# ──────────────────────────────────────────────
# Index
# ──────────────────────────────────────────────
INDEX_NAME = "RAG_system"

# ──────────────────────────────────────────────
# Dynamic settings (DB -> default)
# ──────────────────────────────────────────────
_DEFAULTS = {
    "CHUNK_SIZE": 500,
    "CHUNK_OVERLAP": 100,
    "HYBRID_DENSE_WEIGHT": 0.7,
    "HYBRID_BM25_WEIGHT": 0.3,
    "RERANK_SCORE_GAP": 0.15,
    "TOP_K_RETRIEVAL": 10,
    "TOP_K_DISPLAY": 5,
    "RELEVANCE_THRESHOLD": 0.15,
    "BATCH_SIZE": 32,
}


def _default_tokenizer() -> str:
    """Script-aware tokenizer: Thai words (newmm when pythainlp is installed, else 3-grams),
    CJK 3-grams, Latin words — one index that searches a mixed-language library.
    'thai-newmm', 'char-ngram' and 'simple' stay selectable per library."""
    return "auto"


def _s(v):  # str, blank -> None
    v = str(v).strip()
    return v or None


def _f(v):
    return float(v)


def _i(v):
    return int(float(v))


def _b(v):
    """true/false (also 1/0, yes/no); anything else is not a boolean and is ignored by the resolver."""
    s = str(v).strip().lower()
    if s in ("true", "1", "yes", "on"):
        return True
    if s in ("false", "0", "no", "off"):
        return False
    raise ValueError(f"not a boolean: {v!r}")


def _prompt(v):
    """Prompt override. Literal 'none' = explicitly no prefix; '\\n' becomes a newline."""
    v = str(v)
    if v.strip().lower() == "none":
        return ""
    return v.replace("\\n", "\n")


# attr -> (db key, env var, default or callable, caster)
# A blank DB value or blank env var counts as "unset".
_MANAGED = {
    "MODEL_EMBEDDING":      ("embedding_model",       "EMBEDDING_MODEL",       "Qwen/Qwen3-Embedding-0.6B", _s),
    "MODEL_RERANKER":       ("reranker_model",        "RERANKER_MODEL",        "Qwen/Qwen3-Reranker-0.6B",  _s),
    "RAG_DEVICE":           ("rag_device",            "RAG_DEVICE",            "auto",                      _s),
    "MIN_FREE_VRAM_GB":     ("min_free_vram_gb",      "MIN_FREE_VRAM_GB",      2.0,                         _f),
    # Optional per-model overrides (normally the model family decides these)
    "EMBEDDING_QUERY_PROMPT": ("embedding_query_prompt", "EMBEDDING_QUERY_PROMPT", None,                    _prompt),
    "EMBEDDING_DOC_PROMPT":   ("embedding_doc_prompt",   "EMBEDDING_DOC_PROMPT",   None,                    _prompt),
    "EMBEDDING_MAX_SEQ_LENGTH": ("embedding_max_seq_length", "EMBEDDING_MAX_SEQ_LENGTH", None,              _i),
    "RERANKER_MAX_LENGTH":  ("reranker_max_length",   "RERANKER_MAX_LENGTH",   512,                         _i),
    # Keyword (BM25) slot
    "KEYWORD_RETRIEVER":    ("keyword_retriever",     "KEYWORD_RETRIEVER",     "bm25",                      _s),
    "BM25_VARIANT":         ("bm25_variant",          "BM25_VARIANT",          "okapi",                     _s),
    "BM25_K1":              ("bm25_k1",               "BM25_K1",               1.5,                         _f),
    "BM25_B":               ("bm25_b",                "BM25_B",                0.75,                        _f),
    "KEYWORD_TOKENIZER":    ("keyword_tokenizer",     "KEYWORD_TOKENIZER",     _default_tokenizer,          _s),
    # Retrieval policy — every default reproduces the behaviour before these settings existed
    "HYBRID_MERGE":         ("hybrid_merge",          "HYBRID_MERGE",          "weighted",                  _s),
    "RRF_K":                ("rrf_k",                 "RRF_K",                 60,                          _i),
    "RERANK_MODE":          ("rerank_mode",           "RERANK_MODE",           "auto",                      _s),
    "DIVERSITY_MAX_PER_DOC": ("diversity_max_per_doc", "DIVERSITY_MAX_PER_DOC", 0,                          _i),
    # Document ingestion (core/ingest). Empty values fall back to the defaults below.
    "PDF_PARSER":           ("pdf_parser",            "PDF_PARSER",            "pymupdf",                   _s),
    "PDF_FALLBACK":         ("pdf_fallback",          "PDF_FALLBACK",          "pymupdf",                   _s),
    "PDF_PARSER_FOR_SCAN":  ("pdf_parser_for_scan",   "PDF_PARSER_FOR_SCAN",   "pymupdf",                   _s),
    # docling reads .docx/.pptx/.xlsx/.html/.epub with structure; off = those keep DocumentLoader
    "DOCLING_FORMATS":      ("docling_formats",       "DOCLING_FORMATS",       True,                        _b),
    "OCR_ENGINE":           ("ocr_engine",            "OCR_ENGINE",            "none",                      _s),
    "OCR_MIN_TEXT_RATIO":   ("ocr_min_text_ratio",    "OCR_MIN_TEXT_RATIO",    0.2,                         _f),
    "PARSE_CACHE":          ("parse_cache",           "PARSE_CACHE",           True,                        _b),
}


def _db_raw(key):
    """Raw string from the settings table, or None (no DB / no row / error)."""
    db_path = os.path.join(DATA_DIR, "bookmind.db")
    if not os.path.exists(db_path):
        return None
    try:
        with sqlite3.connect(db_path, timeout=5.0) as conn:
            row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
        return None if (row is None or row[0] is None) else str(row[0])
    except Exception:
        return None


def _get_setting_from_db(key, default):
    """Typed read used for the numeric tuning knobs in _DEFAULTS."""
    val = _db_raw(key)
    if val is None:
        return default
    if val.lower() == "true":
        return True
    if val.lower() == "false":
        return False
    try:
        return float(val) if "." in val else int(val)
    except ValueError:
        return val


def resolve_managed_with_source(name):
    """(value, source) for a managed setting; source is 'db' (saved in Settings), 'env' or 'default'."""
    db_key, env, default, cast = _MANAGED[name]
    for source, raw in (("db", _db_raw(db_key)), ("env", os.getenv(env))):
        if raw is None:
            continue
        # prompt overrides: blank is a legitimate value only via the 'none' literal
        if raw.strip() == "":
            continue
        try:
            return cast(raw), source
        except (TypeError, ValueError):
            continue
    return (default() if callable(default) else default), "default"


def _resolve_managed(name):
    return resolve_managed_with_source(name)[0]


def __getattr__(name):
    if name in _MANAGED:
        return _resolve_managed(name)
    if name in _DEFAULTS:
        return _get_setting_from_db(name.lower(), _DEFAULTS[name])
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


def resolve_model_path(name: str) -> str:
    """
    Turn a configured model name into something loadable.
    An existing local path is used as is. Otherwise, if RAG_MODELS_DIR is set and contains
    a folder named like the model ('org/name' -> 'org-name' or 'name'), that folder is used
    (offline setups). Anything else is passed through as a Hugging Face model id.
    """
    if os.path.exists(name):
        return name
    root = os.getenv("RAG_MODELS_DIR")
    if root:
        for cand in (name.replace("/", "-"), name.split("/")[-1]):
            p = os.path.join(root, cand)
            if os.path.isdir(p):
                return p
    return name


def pick_device(min_free_gb=None):
    """Device for a RAG model: GPU when present and enough VRAM is free, else CPU."""
    device = _resolve_managed("RAG_DEVICE")
    if device == "cpu":
        return "cpu"
    try:
        import torch
    except ImportError:
        return "cpu"
    if not torch.cuda.is_available():
        return "cpu"
    if device == "cuda":
        return "cuda"
    need = (_resolve_managed("MIN_FREE_VRAM_GB") if min_free_gb is None else min_free_gb) * 1024 ** 3
    try:
        free, _total = torch.cuda.mem_get_info()
    except Exception:
        return "cuda"
    return "cuda" if free >= need else "cpu"
