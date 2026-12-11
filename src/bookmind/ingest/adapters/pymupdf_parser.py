"""
PyMuPDF adapter — the behaviour the project had before the parser slot existed.

`opts={"plain": True}` is the parity mode: one block per page holding exactly `page.get_text()`,
no OCR, so `to_plain_text(blocks)` reproduces the old loader byte for byte.

Without `plain`, pages that carry almost no text are rendered at 150 dpi and sent to the
configured OCR engine — that is the only path a scanned Thai book can take. The markdown the
OCR returns is split into heading/table/paragraph blocks (`blocks_from_markdown`), so a scanned
book keeps its sections instead of becoming one paragraph per page.
"""
from __future__ import annotations

import os
from typing import Any, Dict, Optional

try:
    import pymupdf as fitz          # PyMuPDF >= 1.24 (keeps `fitz` as a compatibility shim)
except ImportError:                 # older installs only have the fitz name
    import fitz

from bookmind.ingest.base import Parser, package_version
from bookmind.ingest.markdown import blocks_from_markdown
from bookmind.ingest.registry import register_parser
from bookmind.ingest.types import TEXT_PAGE_MIN, Block, ParsedDocument


def probe_pdf(path: str) -> Dict[str, Any]:
    """Cheap facts about a PDF (no OCR, no rendering) — used by the router to spot scans."""
    pages, chars, with_text = 0, 0, 0
    with fitz.open(path) as doc:
        for page in doc:
            pages += 1
            text = page.get_text()
            chars += len(text)
            if len(text.strip()) >= TEXT_PAGE_MIN:
                with_text += 1
    return {"pages": pages, "chars": chars,
            "text_ratio": (with_text / pages) if pages else 0.0}


class PyMuPDFParser(Parser):
    name = "pymupdf"
    version = f"{package_version('PyMuPDF')}+bm2"      # +bm2: OCR markdown is split into blocks
    extensions = (".pdf",)

    @classmethod
    def available(cls) -> bool:
        return True          # PyMuPDF is a hard dependency (requirements.txt)

    def parse(self, path: str, *, ocr=None, opts: Optional[Dict[str, Any]] = None) -> ParsedDocument:
        opts = dict(opts or {})
        plain = bool(opts.get("plain"))
        blocks = []
        toc = []
        pages = chars = with_text = 0
        scanned_pages = 0

        with fitz.open(path) as doc:
            pages = doc.page_count
            toc = [{"level": int(lvl), "title": str(title), "page": int(page), "block": None}
                   for lvl, title, page in (doc.get_toc(simple=True) or [])]
            for number, page in enumerate(doc, start=1):
                text = page.get_text()
                chars += len(text)
                if len(text.strip()) >= TEXT_PAGE_MIN:
                    with_text += 1

                if not plain and ocr is not None and len(text.strip()) < TEXT_PAGE_MIN:
                    png = page.get_pixmap(dpi=150).tobytes("png")
                    recognised = (ocr.ocr_image(png) or "").strip()
                    if recognised:
                        scanned_pages += 1
                        page_blocks = blocks_from_markdown(recognised, page=number)
                        for block in page_blocks:
                            block.meta["ocr"] = ocr.name
                        blocks.extend(page_blocks)
                        continue

                blocks.append(Block(text=text, kind="paragraph", page=number))

        source = {
            "path": os.path.abspath(path),
            "file_name": os.path.basename(path),
            "pages": pages,
            "chars": chars,
            "text_ratio": (with_text / pages) if pages else 0.0,
            "scanned_pages": scanned_pages,
            "warnings": [],
        }
        return ParsedDocument(blocks=blocks, title=os.path.splitext(os.path.basename(path))[0],
                              toc=toc, source=source, parser=self.name, parser_version=self.version,
                              ocr=(ocr.name if ocr is not None and scanned_pages else None))


register_parser("pymupdf", PyMuPDFParser, PyMuPDFParser.extensions)
