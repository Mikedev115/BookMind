"""
Docling adapter — layout-aware PDF reading (headings, reading order, tables) for the parser slot.

Deliberately depends on ONE docling call: `export_to_markdown()`. The document object model of
docling changes between releases; its markdown export has been stable, and the markdown already
carries the headings and tables the chunker needs. `_convert_markdown` is the seam tests use,
so the mapping is covered without the library installed.

Docling is optional: `available()` checks for the module, and nothing here imports it at module
level, so a machine without it behaves exactly as before.
"""
from __future__ import annotations

import importlib.util
import os
from typing import Any, Dict, Optional, Tuple

from bookmind.ingest.base import Parser, package_version
from bookmind.ingest.markdown import blocks_from_markdown, toc_from_blocks
from bookmind.ingest.registry import register_parser
from bookmind.ingest.types import ParsedDocument


def _convert_markdown(path: str) -> Tuple[str, int]:
    """(markdown, page_count) for one file. Imported lazily so docling stays optional."""
    from docling.document_converter import DocumentConverter

    result = DocumentConverter().convert(path)
    document = result.document
    markdown = document.export_to_markdown()
    pages = 0
    try:
        pages = len(getattr(document, "pages", {}) or {})
    except Exception:
        pages = 0
    return markdown or "", pages


class DoclingParser(Parser):
    name = "docling"
    version = package_version("docling")
    extensions = (".pdf",)

    @classmethod
    def available(cls) -> bool:
        return importlib.util.find_spec("docling") is not None

    def describe(self) -> Dict[str, Any]:
        info = super().describe()
        info["exports"] = ["markdown"]
        return info

    def parse(self, path: str, *, ocr=None, opts: Optional[Dict[str, Any]] = None) -> ParsedDocument:
        opts = dict(opts or {})
        if opts.get("plain"):
            # Parity mode is owned by PyMuPDF; docling has no plain shape to compare against.
            raise ValueError("docling does not support opts={'plain': True}")

        markdown, pages = _convert_markdown(path)
        blocks = blocks_from_markdown(markdown)
        text = "".join(b.text for b in blocks)
        pages_with_text = len({b.page for b in blocks if b.text.strip() and b.page}) or 0
        if pages:
            ratio = (pages_with_text / pages) if pages_with_text else (1.0 if text.strip() else 0.0)
        else:
            ratio = 1.0 if text.strip() else 0.0

        source = {
            "path": os.path.abspath(path),
            "file_name": os.path.basename(path),
            "pages": pages,
            "chars": len(text),
            "text_ratio": ratio,
            "warnings": [],
        }
        return ParsedDocument(blocks=blocks,
                              title=os.path.splitext(os.path.basename(path))[0],
                              toc=toc_from_blocks(blocks), source=source,
                              parser=self.name, parser_version=self.version,
                              ocr=(ocr.name if ocr is not None else None))


register_parser("docling", DoclingParser, DoclingParser.extensions)
