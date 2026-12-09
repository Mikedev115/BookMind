"""
Registry of document parsers and OCR engines — the same shape as core/retrieval/registry.py.

    register_parser(name, factory, extensions=(".pdf",))
    register_ocr(name, factory)

    create_parser("docling") -> Parser        # LookupError when the name is unknown
    available_parsers() -> [{"name","available","version","extensions","describe"}]

Adapters register themselves on import; the import happens on first use, so an adapter whose
library is not installed never affects start-up. `available()` is always safe to call.
"""
from __future__ import annotations

import importlib
import logging
from typing import Any, Callable, Dict, List, Optional, Tuple

log = logging.getLogger(__name__)


def _one_line(value) -> str:
    """A setting can carry a newline; an unescaped one forges a log record (CWE-117)."""
    return str(value).replace("\r", " ").replace("\n", " ")

_parsers: List[Tuple[str, Callable, Tuple[str, ...]]] = []
_ocrs: Dict[str, Callable] = {}

_BUILTIN_MODULES = (
    "bookmind.ingest.adapters.pymupdf_parser",
    "bookmind.ingest.adapters.docling_parser",
    "bookmind.ingest.adapters.typhoon_ocr",
    "bookmind.ingest.adapters.tesseract_ocr",
)
_loaded = False


def _ensure_builtins():
    global _loaded
    if _loaded:
        return
    _loaded = True
    for module in _BUILTIN_MODULES:
        try:
            importlib.import_module(module)      # each adapter registers itself; no model loads
        except Exception as e:                   # an adapter must never take the app down
            log.warning("parser adapter %s could not be imported: %s", module, _one_line(e))


def register_parser(name: str, factory: Callable, extensions: Tuple[str, ...] = ()):
    name = (name or "").strip().lower()
    if not name:
        raise ValueError("parser name is required")
    _parsers.append((name, factory, tuple(e.lower() for e in extensions)))


def register_ocr(name: str, factory: Callable):
    name = (name or "").strip().lower()
    if not name:
        raise ValueError("ocr name is required")
    _ocrs[name] = factory


def _parser_entry(name: str) -> Tuple[str, Callable, Tuple[str, ...]]:
    _ensure_builtins()
    for entry in _parsers:
        if entry[0] == name.lower():
            return entry
    raise LookupError(f"unknown parser '{name}' (registered: {sorted({e[0] for e in _parsers})})")


def create_parser(name: str = None) -> "Any":
    from bookmind import config
    name = (name or config.PDF_PARSER or "pymupdf").strip().lower()
    return _parser_entry(name)[1]()


def create_ocr(name: str = None) -> Optional["Any"]:
    """None when OCR is off ('none') or the configured engine is not installed."""
    from bookmind import config
    name = (name or config.OCR_ENGINE or "none").strip().lower()
    if name in ("", "none", "off", "false"):
        return None
    _ensure_builtins()
    factory = _ocrs.get(name)
    if factory is None:
        log.warning("unknown ocr engine '%s' (registered: %s)", _one_line(name), sorted(_ocrs))
        return None
    try:
        if not factory.available():
            log.warning("ocr engine '%s' is configured but not available on this machine", _one_line(name))
            return None
        return factory()
    except Exception as e:
        log.warning("ocr engine '%s' could not be created: %s", _one_line(name), _one_line(e))
        return None


def _describe(factory: Callable) -> Dict[str, Any]:
    try:
        available = bool(factory.available())
    except Exception:
        available = False
    info: Dict[str, Any] = {"name": str(getattr(factory, "name", "")),
                            "available": available,
                            "version": str(getattr(factory, "version", "unknown")),
                            "extensions": list(getattr(factory, "extensions", ()) or ())}
    try:
        info["describe"] = factory().describe()
    except Exception:
        info["describe"] = {}
    return info


def available_parsers() -> List[Dict[str, Any]]:
    _ensure_builtins()
    return sorted((_describe(f) for _, f, _ext in _parsers), key=lambda d: d["name"])


def available_ocrs() -> List[Dict[str, Any]]:
    _ensure_builtins()
    return sorted((_describe(f) for f in _ocrs.values()), key=lambda d: d["name"])


def parser_names() -> List[str]:
    _ensure_builtins()
    return sorted({name for name, _, _ in _parsers})


def ocr_names() -> List[str]:
    _ensure_builtins()
    return sorted(_ocrs)


def extensions_of(name: str) -> Tuple[str, ...]:
    try:
        return _parser_entry(name)[2]
    except LookupError:
        return ()
