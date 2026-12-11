"""
Docling document -> blocks. The structural half of the Docling adapter, kept free of the library.

`DoclingDocument.export_to_dict()` is a plain JSON tree: `body.children` holds the reading order,
every entry a `{"$ref": "#/texts/3"}` into one of the item lists. Walking that tree depth-first is
what `export_to_markdown()` does internally; doing it here keeps the page number, the bbox, the
heading level and the block kind the markdown export throws away.

Nothing in this module imports docling — it takes the dict, so the mapping is testable without it.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Set, Tuple

from bookmind.ingest.markdown import toc_from_blocks
from bookmind.ingest.types import Block

# Item lists of the export, by the first segment of their `self_ref` ("#/texts/0" -> "texts").
_ITEM_LISTS = ("texts", "tables", "pictures", "groups", "key_value_items", "form_items")

# label -> Block.kind. A label that is not listed stays a paragraph: its text is real, and a
# heading must never be silently demoted by an unfamiliar name.
_LABEL_KIND = {
    "title": "heading",
    "section_header": "heading",
    "text": "paragraph",
    "paragraph": "paragraph",
    "reference": "paragraph",
    "list_item": "list",
    "table": "table",
    "code": "code",
    "picture": "figure",
    "caption": "caption",
    "formula": "paragraph",
}


def _ref_of(entry: Any) -> Optional[str]:
    """The `$ref` of a child entry, or the string itself."""
    if isinstance(entry, str):
        return entry
    if isinstance(entry, dict):
        return entry.get("$ref") or entry.get("cref")
    return None


def _number(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(str(value))
    except (TypeError, ValueError):
        return None


def _index(doc: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """self_ref -> item, for every item list of the export."""
    index: Dict[str, Dict[str, Any]] = {}
    for name in _ITEM_LISTS:
        for position, item in enumerate(doc.get(name) or []):
            if isinstance(item, dict):
                index[str(item.get("self_ref") or f"#/{name}/{position}")] = item
    return index


def _page_and_bbox(item: Dict[str, Any]) -> Tuple[Optional[int], Optional[Tuple[float, float, float, float]]]:
    """(page_no, (l, t, r, b)) from the first provenance entry; (None, None) when there is none."""
    prov = [p for p in (item.get("prov") or []) if isinstance(p, dict)]
    first = prov[0] if prov else {}
    number = _number(first.get("page_no"))
    page = int(number) if number is not None else None
    bbox = None
    box = first.get("bbox")
    if isinstance(box, dict):
        edges = [_number(box.get(side)) for side in ("l", "t", "r", "b")]
        if all(edge is not None for edge in edges):
            bbox = (edges[0], edges[1], edges[2], edges[3])
    return page, bbox


def _heading_level(label: str, item: Dict[str, Any]) -> int:
    if label == "title":
        return 1
    level = _number(item.get("level"))
    return max(1, min(6, int(level))) if level is not None else 1


def _cell_text(value: Any) -> str:
    """One cell on one line; a pipe inside the text must not split the markdown row."""
    return " ".join(str(value or "").split()).replace("|", "\\|")


def table_to_markdown(data: Optional[Dict[str, Any]]) -> str:
    """A pipe table from `data.table_cells`, in start_row/start_col order, header row separated.

    A cell spanning several rows or columns writes its text at its start position; the covered
    positions stay empty, which is how a GFM reader expects a merged cell to look.
    """
    data = data or {}
    cells = [cell for cell in (data.get("table_cells") or []) if isinstance(cell, dict)]
    if not cells:
        return ""
    grid: Dict[int, Dict[int, str]] = {}
    header_rows: Set[int] = set()
    rows = int(_number(data.get("num_rows")) or 0)
    cols = int(_number(data.get("num_cols")) or 0)
    for cell in cells:
        row = int(_number(cell.get("start_row_offset_idx")) or 0)
        col = int(_number(cell.get("start_col_offset_idx")) or 0)
        grid.setdefault(row, {})[col] = _cell_text(cell.get("text"))
        rows = max(rows, row + 1)
        cols = max(cols, col + 1)
        if cell.get("column_header") or cell.get("row_section"):
            header_rows.add(row)
    if not header_rows:                    # no marked header: the first row is the header
        header_rows = {0}
    separator_after = max(header_rows)

    lines: List[str] = []
    for row in range(rows):
        cells_of_row = grid.get(row, {})
        lines.append("| " + " | ".join(cells_of_row.get(col, "") for col in range(cols)) + " |")
        if row == separator_after:
            lines.append("| " + " | ".join("---" for _ in range(cols)) + " |")
    return "\n".join(lines)


def _picture_text(item: Dict[str, Any], index: Dict[str, Dict[str, Any]],
                  children: List[str]) -> str:
    """Caption text of a figure, for captions that are references and not children of it.

    A caption docling placed under the picture is visited as its own `caption` block; taking it
    here too would put the same sentence in the document twice.
    """
    inside = set(children)
    texts: List[str] = []
    for entry in item.get("captions") or []:
        ref = _ref_of(entry)
        if not ref or ref in inside:
            continue
        caption = index.get(ref) or {}
        value = str(caption.get("text") or caption.get("orig") or "").strip()
        if value:
            texts.append(value)
    return "\n".join(texts)


def _block_for(collection: str, item: Dict[str, Any], index: Dict[str, Dict[str, Any]],
               children: List[str]) -> Optional[Block]:
    label = str(item.get("label") or "")
    if collection == "tables":
        kind, text = "table", table_to_markdown(item.get("data"))
    elif collection == "pictures":
        kind, text = "figure", _picture_text(item, index, children)
    else:
        kind = _LABEL_KIND.get(label, "paragraph")
        text = str(item.get("text") or item.get("orig") or "").strip()
    if not text and kind != "figure":         # a figure keeps its place even with no caption
        return None
    page, bbox = _page_and_bbox(item)
    meta: Dict[str, Any] = {}
    if label == "formula":
        meta["formula"] = True
    return Block(text=text, kind=kind,
                 level=_heading_level(label, item) if kind == "heading" else 0,
                 page=page, bbox=bbox, meta=meta)


def blocks_from_docling(doc: Dict[str, Any]) -> Tuple[List[Block], List[Dict[str, Any]]]:
    """(blocks in reading order, toc) for a `DoclingDocument.export_to_dict()`.

    Reading order is the order of `body.children`, depth-first: a group carries the items that
    belong under it, and iterating the per-type lists instead would scatter the document.
    """
    doc = doc or {}
    index = _index(doc)
    blocks: List[Block] = []
    seen: Set[str] = set()

    def walk(ref: Optional[str]) -> None:
        item = index.get(ref or "")
        if item is None or not ref or ref in seen:
            return
        seen.add(ref)
        segments = ref.split("/")
        collection = segments[1] if len(segments) >= 3 else ""
        children = [child for child in (_ref_of(entry) for entry in (item.get("children") or []))
                    if child]
        if collection == "groups":                 # a container: its items are the content
            for child in children:
                walk(child)
            return
        if collection == "pictures":               # caption taken as the figure's text is not repeated
            inside = set(children)
            for entry in item.get("captions") or []:
                caption_ref = _ref_of(entry)
                if caption_ref and caption_ref not in inside:
                    seen.add(caption_ref)
        block = _block_for(collection, item, index, children)
        if block is not None:
            blocks.append(block)
        for child in children:
            walk(child)

    for entry in (doc.get("body") or {}).get("children") or []:
        walk(_ref_of(entry))
    return blocks, toc_from_blocks(blocks)
