"""
Parse cache: one JSON file per (file content, parser, parser version, ocr, ocr version, opts).

Why this exists: trying a new OCR/parser model must not mean re-embedding the library. Parsed
output is written here first; the index is rebuilt from it only when the user asks. Swapping the
parser back finds the old entry again, so the previous behaviour is one setting away.

Key = sha256(file)[:16] . parser-version . ocr-version . sha256(opts)[:8]
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from typing import Any, Dict, Optional

from bookmind import config
from bookmind.ingest.types import ParsedDocument
from bookmind.rag.index_meta import atomic_write

log = logging.getLogger(__name__)

_SLUG = re.compile(r"[^a-z0-9]+")


def _one_line(value) -> str:
    return str(value).replace("\r", " ").replace("\n", " ")


def cache_dir() -> str:
    return os.path.join(config.STORAGE_DIR, "parse_cache")


def enabled() -> bool:
    try:
        return bool(config.PARSE_CACHE)
    except Exception:
        return True


def _slug(text: str, limit: int = 24) -> str:
    return (_SLUG.sub("-", str(text).lower()).strip("-") or "x")[:limit]


def file_sha256(path: str, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def cache_key(sha: str, parser: str, parser_version: str, opts: Optional[Dict[str, Any]],
              ocr: Optional[str] = None, ocr_version: str = "") -> str:
    opts_hash = hashlib.sha256(json.dumps(opts or {}, sort_keys=True, ensure_ascii=False)
                               .encode("utf-8")).hexdigest()[:8]
    return (f"{sha[:16]}.{_slug(parser)}-{_slug(parser_version)}"
            f".{_slug(ocr or 'none')}-{_slug(ocr_version or '0')}.{opts_hash}")


def key_for_file(path: str, parser: str, parser_version: str, opts=None,
                 ocr: Optional[str] = None, ocr_version: str = "") -> str:
    return cache_key(file_sha256(path), parser, parser_version, opts, ocr, ocr_version)


def _path(key: str) -> str:
    return os.path.join(cache_dir(), f"{key}.json")


def load(key: str) -> Optional[ParsedDocument]:
    if not enabled():
        return None
    try:
        with open(_path(key), "r", encoding="utf-8") as f:
            return ParsedDocument.from_dict(json.load(f))
    except FileNotFoundError:
        return None
    except (OSError, ValueError, TypeError, KeyError) as e:
        log.warning("parse cache entry %s is unreadable and will be rebuilt: %s", key, _one_line(e))
        return None


def save(key: str, doc: ParsedDocument) -> Optional[str]:
    if not enabled():
        return None
    path = _path(key)
    try:
        atomic_write(path, lambda f: json.dump(doc.to_dict(), f, ensure_ascii=False), mode="w")
        return path
    except OSError as e:          # a cache that cannot be written must not fail the ingest
        log.warning("could not write parse cache %s: %s", _one_line(path), _one_line(e))
        return None


def clear(sha: str) -> int:
    """Remove every cached parse of one file (all parser/ocr/opts combinations)."""
    prefix = f"{sha[:16]}."
    removed = 0
    try:
        names = os.listdir(cache_dir())
    except FileNotFoundError:
        return 0
    for name in names:
        if name.startswith(prefix) and name.endswith(".json"):
            try:
                os.remove(os.path.join(cache_dir(), name))
                removed += 1
            except OSError:
                pass
    return removed
