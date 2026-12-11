"""
Routing between parsers and OCR engines, and the one entry point the rest of the app uses:

    parse_file(path) -> ParsedDocument        # router + cache + scan warning + fallback

`auto` means: probe the PDF cheaply (PyMuPDF, no rendering) and send it to PDF_PARSER_FOR_SCAN
when most pages carry no text. Every other parser choice is taken literally, and falls back to
PDF_FALLBACK with a warning when that parser is not installed or reads nothing.
"""
from __future__ import annotations

import importlib
import logging
import os
from typing import Any, Dict, Optional

from bookmind import config
from bookmind.ingest import cache as parse_cache
from bookmind.ingest.base import Ocr
from bookmind.ingest.registry import create_ocr, create_parser
from bookmind.ingest.types import ParsedDocument

log = logging.getLogger(__name__)


def _one_line(value: Any) -> str:
    """Settings and filenames are user input; a newline in a log line forges a log record."""
    return str(value).replace("\r", " ").replace("\n", " ")


def _available(parser) -> bool:
    try:
        return bool(parser.available())
    except Exception:
        return False


def _fallback_name() -> str:
    return (config.PDF_FALLBACK or "pymupdf").strip().lower()


def _auto_name(path: str) -> str:
    if os.path.splitext(path)[1].lower() != ".pdf":
        return "pymupdf"
    try:
        pymupdf_parser = importlib.import_module("bookmind.ingest.adapters.pymupdf_parser")
        facts = pymupdf_parser.probe_pdf(path)
    except Exception as e:
        log.warning("could not probe %s (%s); using pymupdf", _one_line(os.path.basename(path)), _one_line(e))
        return "pymupdf"
    if facts["text_ratio"] < float(config.OCR_MIN_TEXT_RATIO):
        target = (config.PDF_PARSER_FOR_SCAN or "pymupdf").strip().lower()
        log.info("scan detected (text_ratio=%.2f): routing to %s", facts["text_ratio"], target)
        return target
    return "pymupdf"


def pick_parser(path: str, name: Optional[str] = None):
    requested = (name or config.PDF_PARSER or "pymupdf").strip().lower()
    if requested == "auto":
        requested = _auto_name(path)

    try:
        parser = create_parser(requested)
    except LookupError as e:
        log.warning("%s — using fallback %s", _one_line(e), _one_line(_fallback_name()))
        parser = create_parser(_fallback_name())

    if not _available(parser):
        fallback = _fallback_name()
        if parser.name != fallback:
            log.warning("parser '%s' is not installed; using '%s'", _one_line(parser.name), _one_line(fallback))
            parser = create_parser(fallback)
        if not _available(parser):
            raise RuntimeError(
                f"อ่านไฟล์ไม่ได้: ไม่มี parser ที่ใช้งานได้ (ตั้งไว้ '{_one_line(requested)}', "
                f"fallback '{fallback}' ก็ไม่พร้อม) — ตรวจการติดตั้งไลบรารีหรือเปลี่ยน pdf_parser ใน Settings")
    return parser


def docling_handles(path: str) -> bool:
    """True when docling is the better reader for this file: one of the formats the flat text
    loaders read without structure, the flag is on, and the library is installed.

    Pure: reads the extension, `config.DOCLING_FORMATS` and `DoclingParser.available()` only.
    """
    from bookmind.ingest.adapters.docling_parser import DOCLING_FORMATS

    if os.path.splitext(path)[1].lower() not in DOCLING_FORMATS:
        return False
    try:
        if not bool(config.DOCLING_FORMATS):
            return False
    except Exception:
        return False
    try:
        return bool(create_parser("docling").available())
    except Exception:
        return False


def needs_ocr(doc: ParsedDocument) -> bool:
    """True when most pages carry no text — the file is (mostly) images."""
    try:
        return doc.text_ratio < float(config.OCR_MIN_TEXT_RATIO)
    except (TypeError, ValueError):
        return False


def parse_file(path: str, parser: Optional[str] = None, ocr: Any = None,
               opts: Optional[Dict[str, Any]] = None,
               use_cache: Optional[bool] = None) -> ParsedDocument:
    """Read one file through the configured parser, using the cache when it is enabled."""
    opts = dict(opts or {})
    plain = bool(opts.get("plain"))
    chosen = pick_parser(path, parser)
    ocr_obj: Optional[Ocr] = None if plain else (ocr if isinstance(ocr, Ocr) else create_ocr(ocr))
    use_cache = parse_cache.enabled() if use_cache is None else bool(use_cache)

    key = None
    sha = ""
    if use_cache:
        try:
            sha = parse_cache.file_sha256(path)
            key = parse_cache.cache_key(sha, chosen.name, chosen.version, opts,
                                        ocr_obj.name if ocr_obj else None,
                                        ocr_obj.version if ocr_obj else "")
        except OSError as e:
            log.warning("could not hash %s for the parse cache: %s", _one_line(path), _one_line(e))
            key = None
        if key:
            hit = parse_cache.load(key)
            if hit is not None:
                return hit

    try:
        doc = chosen.parse(path, ocr=ocr_obj, opts=opts)
    finally:
        if ocr_obj is not None:
            try:
                ocr_obj.close()
            except Exception as e:
                log.warning("ocr '%s' did not shut down cleanly: %s", _one_line(ocr_obj.name), e)

    doc.parser = doc.parser or chosen.name
    doc.parser_version = doc.parser_version or chosen.version
    # Only a parser that actually drives the OCR object may claim it: docling brings its own
    # pipeline (`uses_ocr = False`), so recording the engine here would be a false report.
    if ocr_obj is not None and doc.ocr is None and getattr(chosen, "uses_ocr", True):
        doc.ocr = ocr_obj.name
    if sha:
        doc.source.setdefault("sha256", sha)

    # The fallback reader is PyMuPDF: it can only help on a PDF. A .docx sent to docling that came
    # back empty must reach its own loader, never a PDF reader that would raise or read nothing.
    if not plain and (not doc.blocks or doc.chars == 0) and chosen.name != _fallback_name() \
            and os.path.splitext(path)[1].lower() == ".pdf":
        fallback = pick_parser(path, _fallback_name())
        log.warning("parser '%s' returned no text for %s; trying '%s'",
                    _one_line(chosen.name), _one_line(os.path.basename(path)), fallback.name)
        doc = fallback.parse(path, ocr=ocr_obj, opts=opts)
        doc.parser, doc.parser_version = fallback.name, fallback.version
        doc.source.setdefault("warnings", []).append(
            f"parser '{chosen.name}' อ่านไฟล์นี้ไม่ได้รับข้อความ จึงใช้ '{fallback.name}' แทน")

    if not plain and ocr_obj is None and needs_ocr(doc):
        doc.source.setdefault("warnings", []).append(
            "ไฟล์นี้เป็นภาพสแกน (หน้ามีข้อความน้อยมาก) แต่ยังไม่ได้เปิด OCR — "
            "ตั้ง ocr_engine ใน Settings (เช่น typhoon) แล้วอ่านไฟล์นี้ใหม่")

    if key:
        parse_cache.save(key, doc)
    return doc
