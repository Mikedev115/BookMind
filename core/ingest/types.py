"""
Datatypes of the ingestion layer.

A parser turns one file into a ParsedDocument: an ordered list of Blocks (what the text IS:
heading, paragraph, table, ...) plus the document outline. The chunker works on blocks, so a
heading survives all the way into the index; the old text-only loaders lose it before chunking.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

# A page with fewer stripped characters than this is treated as image-only by the adapters.
TEXT_PAGE_MIN = 100

BLOCK_KINDS = ("heading", "paragraph", "table", "list", "code", "figure", "caption")


@dataclass
class Block:
    text: str
    kind: str = "paragraph"
    level: int = 0                      # heading level 1..6; 0 for everything else
    page: Optional[int] = None          # 1-based page number, when the parser knows it
    bbox: Optional[Tuple[float, float, float, float]] = None
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {"text": self.text, "kind": self.kind, "level": int(self.level),
                "page": self.page, "bbox": list(self.bbox) if self.bbox else None,
                "meta": dict(self.meta)}

    @classmethod
    def from_dict(cls, obj: Dict[str, Any]) -> "Block":
        bbox = obj.get("bbox")
        return cls(text=str(obj.get("text", "")), kind=str(obj.get("kind") or "paragraph"),
                   level=int(obj.get("level") or 0),
                   page=obj.get("page"),
                   bbox=tuple(bbox) if bbox else None,
                   meta=dict(obj.get("meta") or {}))


@dataclass
class ParsedDocument:
    blocks: List[Block] = field(default_factory=list)
    title: str = ""
    toc: List[Dict[str, Any]] = field(default_factory=list)
    source: Dict[str, Any] = field(default_factory=dict)
    parser: str = ""
    parser_version: str = ""
    ocr: Optional[str] = None

    # ── derived facts used by the router and the index meta ──
    @property
    def pages(self) -> int:
        return int(self.source.get("pages") or 0)

    @property
    def chars(self) -> int:
        if "chars" in self.source:
            return int(self.source["chars"] or 0)
        return sum(len(b.text) for b in self.blocks)

    @property
    def text_ratio(self) -> float:
        """Share of pages that carry real text. Low means the file is (mostly) scanned images."""
        if "text_ratio" in self.source:
            try:
                return float(self.source["text_ratio"])
            except (TypeError, ValueError):
                pass
        return 1.0 if self.blocks else 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {"blocks": [b.to_dict() for b in self.blocks], "title": self.title,
                "toc": [dict(t) for t in self.toc], "source": dict(self.source),
                "parser": self.parser, "parser_version": self.parser_version, "ocr": self.ocr}

    @classmethod
    def from_dict(cls, obj: Dict[str, Any]) -> "ParsedDocument":
        return cls(blocks=[Block.from_dict(b) for b in obj.get("blocks") or []],
                   title=str(obj.get("title") or ""),
                   toc=[dict(t) for t in obj.get("toc") or []],
                   source=dict(obj.get("source") or {}),
                   parser=str(obj.get("parser") or ""),
                   parser_version=str(obj.get("parser_version") or ""),
                   ocr=obj.get("ocr"))
