"""
Markdown <-> blocks. Parsers that only give markdown (docling, marker, a VLM OCR) still produce
the structure the chunker needs, because headings, tables and code fences are visible in it.

`to_markdown` is also how a parsed document goes back to plain text for the chunker: headings
stay as `#` lines so TextChunker starts a new chunk per section, tables stay on their own lines.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List

from bookmind.ingest.types import Block

_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
_LIST = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
_TABLE_SEP = re.compile(r"^\s*\|?[\s:|-]+\|[\s:|-]*$")


def blocks_from_markdown(md: str, page: int = None) -> List[Block]:
    """Group markdown lines into blocks. Consecutive lines of one kind stay together."""
    blocks: List[Block] = []
    lines = (md or "").splitlines()
    i = 0

    def flush(text: str, kind: str, level: int = 0):
        body = text.strip("\n")
        if body.strip():
            blocks.append(Block(text=body, kind=kind, level=level, page=page))

    while i < len(lines):
        line = lines[i]
        fence = line.strip().startswith("```")
        if fence:
            lang = line.strip()[3:].strip()
            i += 1
            body = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                body.append(lines[i])
                i += 1
            i += 1                                   # closing fence (or end of text)
            flush("\n".join(body), "code")
            if lang:
                blocks[-1].meta["lang"] = lang
            continue

        heading = _HEADING.match(line)
        if heading:
            flush(heading.group(2), "heading", level=len(heading.group(1)))
            i += 1
            continue

        if line.lstrip().startswith("|"):
            body = []
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                if not _TABLE_SEP.match(lines[i]):
                    body.append(lines[i].rstrip())
                i += 1
            flush("\n".join(body), "table")
            continue

        if _LIST.match(line):
            body = []
            while i < len(lines) and (not lines[i].strip() or _LIST.match(lines[i])):
                body.append(lines[i])
                i += 1
            flush("\n".join(body), "list")
            continue

        if not line.strip():
            i += 1
            continue

        body = []
        while i < len(lines) and lines[i].strip() and not _HEADING.match(lines[i]) \
                and not lines[i].lstrip().startswith("|") and not _LIST.match(lines[i]) \
                and not lines[i].strip().startswith("```"):
            body.append(lines[i])
            i += 1
        flush("\n".join(body), "paragraph")

    return blocks


def toc_from_blocks(blocks: List[Block]) -> List[Dict[str, Any]]:
    """Outline from heading blocks; `block` is the index in `blocks` (replaces a page number)."""
    return [{"level": b.level, "title": b.text, "page": b.page, "block": i}
            for i, b in enumerate(blocks) if b.kind == "heading" and b.text.strip()]


def to_markdown(blocks: List[Block]) -> str:
    out: List[str] = []
    for b in blocks:
        text = b.text.strip("\n")
        if not text:
            continue
        if b.kind == "heading":
            out.append("#" * max(1, min(6, int(b.level or 1))) + " " + text.strip())
        elif b.kind == "code":
            out.append("```\n" + text + "\n```")
        else:
            out.append(text)
    return "\n\n".join(out)


def to_plain_text(blocks: List[Block]) -> str:
    """Text-only shape: one newline per block, no separators. PyMuPDF's old loader produced
    exactly `page.get_text() + "\n"` per page, and one block per page reproduces it byte for byte."""
    return "".join(b.text + "\n" for b in blocks)
