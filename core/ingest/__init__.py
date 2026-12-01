"""
Ingestion layer: one pluggable slot per "how do we turn a file into text we can trust".

    from core.ingest import parse, to_markdown
    doc = parse("book.pdf")                 # router + cache + provenance
    text = to_markdown(doc.blocks)          # headings stay headings

Adapters live in core/ingest/adapters and register themselves (core/ingest/registry.py).
"""
from core.ingest.base import Ocr, Parser
from core.ingest.markdown import blocks_from_markdown, to_markdown, to_plain_text, toc_from_blocks
from core.ingest.registry import (
    available_ocrs, available_parsers, create_ocr, create_parser, register_ocr, register_parser,
)
from core.ingest.router import needs_ocr, parse_file as parse, pick_parser
from core.ingest.types import Block, ParsedDocument, TEXT_PAGE_MIN

__all__ = [
    "Block", "ParsedDocument", "Parser", "Ocr", "TEXT_PAGE_MIN",
    "parse", "pick_parser", "needs_ocr",
    "to_markdown", "to_plain_text", "blocks_from_markdown", "toc_from_blocks",
    "register_parser", "create_parser", "available_parsers",
    "register_ocr", "create_ocr", "available_ocrs",
]
