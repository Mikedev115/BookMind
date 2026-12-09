"""
Where the library's files live, and the small helpers shared by the upload routes, the ingestor
and the rebuild scripts.

    data/uploads/   the library: one source file per document (build_index.py / rebuild read this folder)
    data/tmp/       chat attachments: temporary, never indexed, purged after TEMP_MAX_AGE

Keeping the two apart matters: anything under data/uploads is treated as a book the next time the
index is rebuilt.
"""
from __future__ import annotations

import os
import re
import time
import uuid
from typing import Optional

from bookmind import config

TEMP_MAX_AGE = 24 * 3600   # seconds a chat attachment is kept

# Older versions stored chat attachments in data/uploads as "<uuid4><ext>"; rebuilds must not index them.
_TEMP_NAME = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}(\.[^./\\]+)?$", re.IGNORECASE
)


def upload_dir() -> str:
    return os.path.join(config.DATA_DIR, "uploads")


def temp_dir() -> str:
    return os.path.join(config.DATA_DIR, "tmp")


def is_temp_name(filename: str) -> bool:
    """True for names produced by new_temp_path() (legacy attachments that ended up in the library folder)."""
    return bool(_TEMP_NAME.match(os.path.basename(filename or "")))


def safe_filename(name: Optional[str]) -> Optional[str]:
    """Client-supplied file name -> plain base name (no directories, no leading dots); None if nothing is left."""
    base = os.path.basename((name or "").replace("\\", "/")).strip().lstrip(".")
    return base or None


def is_inside(directory: str, path: str) -> bool:
    """True when `path` really lies inside `directory` (symlinks and '..' resolved)."""
    try:
        d = os.path.realpath(directory)
        p = os.path.realpath(path)
        return os.path.commonpath([d, p]) == d and p != d
    except (ValueError, OSError):
        return False


def new_temp_path(original_name: Optional[str]) -> str:
    """A fresh, unguessable path in the temp folder that keeps the original extension."""
    ext = os.path.splitext(safe_filename(original_name) or "")[1]
    os.makedirs(temp_dir(), exist_ok=True)
    return os.path.join(temp_dir(), f"{uuid.uuid4()}{ext}")


def purge_temp(max_age: float = TEMP_MAX_AGE) -> int:
    """Delete temp attachments older than max_age seconds. Returns how many were removed."""
    folder = temp_dir()
    if not os.path.isdir(folder):
        return 0
    cutoff, removed = time.time() - max_age, 0
    for name in os.listdir(folder):
        path = os.path.join(folder, name)
        try:
            if os.path.isfile(path) and os.path.getmtime(path) < cutoff:
                os.remove(path)
                removed += 1
        except OSError:
            continue
    return removed
