"""
Docling adapter — layout-aware reading (headings, reading order, tables, pages) for the parser slot.

`_convert_document` is the one call into docling: it returns `DoclingDocument.export_to_dict()`
and the page count, and `blocks_from_docling` maps that dict onto blocks. The dict is docling's
documented export, so the page number, bbox, heading level and block kind survive — everything
`export_to_markdown()` used to throw away. `_convert_document` is the seam tests replace, so the
mapping is covered without the library installed.

Docling is optional: nothing here imports it at module level, so a machine without it behaves
exactly as before.
"""
from __future__ import annotations

import importlib.util
import os
from typing import Any, Dict, Optional, Tuple

from bookmind.ingest.base import Parser, package_version
from bookmind.ingest.docling_document import blocks_from_docling
from bookmind.ingest.registry import register_parser
from bookmind.ingest.types import ParsedDocument

# Formats docling reads structurally. The PDF slot already owns .pdf; these are the ones the text
# loaders (python-docx, python-pptx, pandas, BeautifulSoup) read flat, without headings or tables.
DOCLING_FORMATS = (".docx", ".pptx", ".xlsx", ".html", ".htm", ".epub")


def _convert_document(path: str) -> Tuple[Dict[str, Any], int]:
    """(DoclingDocument.export_to_dict(), page count) for one file. Imported lazily on purpose."""
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import HeadingHierarchyOptions, PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    # Docling detects headings but leaves every one at level 1 unless this stage is asked for;
    # the outline needs the real depth, so it is switched on for the PDF pipeline only.
    pipeline = PdfPipelineOptions()
    pipeline.heading_hierarchy_options = HeadingHierarchyOptions(enabled=True)
    converter = DocumentConverter(format_options={
        InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline)})

    document = converter.convert(path).document
    pages = len(getattr(document, "pages", {}) or {})
    return document.export_to_dict(), pages


class DoclingParser(Parser):
    name = "docling"
    version = f"{package_version('docling')}+bm2"       # +bm2: document bridge, not markdown
    extensions = (".pdf",) + DOCLING_FORMATS
    uses_ocr = False        # docling OCRs inside its own pipeline; the engine handed in is unused

    @classmethod
    def available(cls) -> bool:
        return importlib.util.find_spec("docling") is not None

    def describe(self) -> Dict[str, Any]:
        info = super().describe()
        info["exports"] = ["blocks", "toc", "pages", "bbox"]
        return info

    def parse(self, path: str, *, ocr=None, opts: Optional[Dict[str, Any]] = None) -> ParsedDocument:
        opts = dict(opts or {})
        if opts.get("plain"):
            # Parity mode is owned by PyMuPDF; docling has no plain shape to compare against.
            raise ValueError("docling does not support opts={'plain': True}")

        document, pages = _convert_document(path)
        blocks, toc = blocks_from_docling(document)
        text = "".join(b.text for b in blocks)
        # Real share of pages that carry text — a scan read by docling must not look complete.
        pages_with_text = len({b.page for b in blocks if b.text.strip() and b.page})
        ratio = (pages_with_text / pages) if pages else (1.0 if text.strip() else 0.0)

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
                              toc=toc, source=source,
                              parser=self.name, parser_version=self.version,
                              ocr=None)      # we cannot say which engine/docling used, so we do not claim one


register_parser("docling", DoclingParser, DoclingParser.extensions)
