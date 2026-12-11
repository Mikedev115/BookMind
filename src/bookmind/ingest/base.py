"""
Interfaces of the ingestion slots: Parser (file -> ParsedDocument) and Ocr (page image -> text).

Both are cheap to construct: no model and no heavy import happens in __init__. `available()` is
how the router and the Settings page ask "can this machine run it", and it must never raise.
`version` goes into the parse-cache key, so a library upgrade re-parses instead of serving
results produced by another version.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Tuple

from bookmind.ingest.types import ParsedDocument


def package_version(name: str, default: str = "unknown") -> str:
    """Installed version of a distribution, or `default` when it is not installed."""
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:
        return default


class Parser(ABC):
    name: str = ""
    version: str = "unknown"
    extensions: Tuple[str, ...] = ()
    # True when `parse` really sends pages through the `ocr` object it is given. docling runs its
    # own OCR pipeline, so the router must not record the engine it was handed as the one used.
    uses_ocr: bool = True

    @classmethod
    def available(cls) -> bool:
        return True

    def describe(self) -> Dict[str, Any]:
        return {"parser": self.name, "version": self.version, "extensions": list(self.extensions)}

    @abstractmethod
    def parse(self, path: str, *, ocr: Optional["Ocr"] = None,
              opts: Optional[Dict[str, Any]] = None) -> ParsedDocument:
        """Read one file. Must not print to stdout; raise only when the file cannot be read at all.

        opts every adapter must understand: {"plain": True} = return the text-only shape of the
        file (one block per page, no OCR, no markdown), which is what the parity check compares.
        """


class Ocr(ABC):
    name: str = ""
    version: str = "unknown"

    @classmethod
    def available(cls) -> bool:
        return True

    def describe(self) -> Dict[str, Any]:
        return {"ocr": self.name, "version": self.version}

    @abstractmethod
    def ocr_image(self, png: bytes) -> str:
        """One page image -> text/markdown. Return "" when the page has nothing readable."""

    def close(self) -> None:
        """Release the model/VRAM this adapter holds. Called after a document is parsed."""
