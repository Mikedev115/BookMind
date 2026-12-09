"""The tools an external agent sees. One definition per capability, shaped for MCP.

The shapes come from the same place the agent's own tools do (`tools/registry.py`), but
these are written against the `Searcher` contract only — no agent loop, no session, no
`[n]`. An outside caller keeps `chunk_id` between calls, which is the whole point: it can
search now and read the passage a turn later.

`ask_bookmind` is the one tool that spends an LLM: the caller gets BookMind's own answer
with citations. Every other tool returns evidence and lets the caller's model do the rest.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List

from bookmind.platform import editions

MAX_TEXT = 1800          # characters of one passage — enough to quote, short enough for any context
MAX_RESULTS = 15


class ToolError(Exception):
    """Reported as isError content: the caller reads it and adjusts the request."""


def _clip(text: str, limit: int = MAX_TEXT) -> str:
    return text if len(text) <= limit else text[:limit] + "…"


def _row(row: Dict[str, Any], mark: str = "") -> str:
    head = f"[chunk {row['id']}] {row.get('title') or 'untitled'}"
    if row.get("heading"):
        head += f" · {row['heading']}"
    if row.get("page_from"):
        head += f" · p.{row['page_from']}"
    head += f" · relevance {float(row.get('score') or 0):.2f}"
    return f"{head}{mark}\n{_clip(row.get('text') or '')}"


def _blocks(rows: List[Dict[str, Any]], focus: int = None) -> str:
    return "\n\n---\n\n".join(_row(r, "  ←" if focus is not None and r["id"] == focus else "") for r in rows)


def _guarded(fn: Callable[[Dict[str, Any]], str]) -> Callable[[Dict[str, Any]], str]:
    """A failure the caller can act on stays readable: the service's own message is passed
    through as isError content. Without this, a 503 or a closed port reached MCP clients as
    the word 'RemoteError' and nothing else."""
    def call(args: Dict[str, Any]) -> str:
        from bookmind.rag.remote import RemoteError

        try:
            return fn(args)
        except ToolError:
            raise
        except (FileNotFoundError, RemoteError) as e:
            raise ToolError(str(e) or type(e).__name__) from e

    return call


def build_tools(searcher_for: Callable[[], Any], ask: Callable[[str], str]) -> List[Dict[str, Any]]:
    """`searcher_for()` is called lazily: listing tools must not open a store or load a model."""

    def search_books(args: Dict[str, Any]) -> str:
        query = str(args.get("query") or "").strip()
        if not query:
            raise ToolError("ต้องระบุ query")
        try:
            top_k = max(1, min(int(args.get("top_k") or 8), MAX_RESULTS))
        except (TypeError, ValueError):
            top_k = 8
        doc = str(args.get("doc") or "").strip()
        category = str(args.get("category") or "").strip()
        try:
            year = int(args["year"]) if args.get("year") not in (None, "") else None
        except (TypeError, ValueError):
            raise ToolError("year ต้องเป็นปี ค.ศ. เป็นตัวเลข เช่น 2024")
        hits = searcher_for().search_detailed(
            query, top_k=top_k, titles=[doc] if doc else None, categories=[category] if category else None,
            year=year, include_superseded=bool(args.get("include_superseded")))
        if not hits:
            where = f" in {doc or category}" if (doc or category) else ""
            return f'ไม่พบข้อความที่ตรงกับ "{query}"{where} — ลองคำอื่น หรือตัดตัวกรองออก'
        warning = editions.validity_warning(hits)
        head = f"พบ {len(hits)} passage (ข้อความจากคลังของผู้ใช้เอง — ยกมาอ้างตามจริง ห้ามแต่ง):"
        if warning:
            head = f"⚠ {warning}\n\n" + head
        return head + "\n\n" + _blocks(hits)

    def read_book(args: Dict[str, Any]) -> str:
        try:
            chunk_id = int(args.get("chunk_id"))
        except (TypeError, ValueError):
            raise ToolError("ต้องระบุ chunk_id (ได้จาก search_books)")
        before = max(0, min(int(args.get("before") or 1), 5))
        after = max(0, min(int(args.get("after") or 1), 5))
        rows = searcher_for().neighbors(chunk_id, before=before, after=after)
        if not rows:
            raise ToolError(f"ไม่พบ passage ของ chunk {chunk_id}")
        return _blocks(rows, focus=chunk_id)

    def list_books(args: Dict[str, Any]) -> str:
        needle = str(args.get("filter") or "").strip().casefold()
        docs = searcher_for().list_documents()
        if needle:
            docs = [d for d in docs if needle in (str(d.get("title") or "") + " " + str(d.get("category") or "")).casefold()]
        if not docs:
            return "ไม่พบเอกสารในคลัง"
        lines = []
        for d in docs[:100]:
            label = editions.edition_label(d.get("year"), str(d.get("edition_status") or "unknown"))
            lines.append(f"- {d['title']}" + (f" [{d['category']}]" if d.get("category") else "")
                         + f" — {d['chunks']} passages · doc_id={d.get('doc_id')}"
                         + (f" · {label}" if label else " · ไม่ระบุปี"))
        more = f"\n(+{len(docs) - 100} รายการ; ใส่ filter เพื่อแคบลง)" if len(docs) > 100 else ""
        return f"{len(docs)} เอกสาร:\n" + "\n".join(lines) + more

    def book_outline(args: Dict[str, Any]) -> str:
        doc = str(args.get("doc") or "").strip()
        if not doc:
            raise ToolError("ต้องระบุ doc (ส่วนหนึ่งของชื่อเล่ม)")
        entries = searcher_for().outline(title=doc)
        if not entries:
            return f"ไม่พบสารบัญของ '{doc}' — ใช้ search_books แล้วต่อด้วย read_book"
        lines = []
        for i, entry in enumerate(entries[:200], 1):
            page = f" (หน้า {entry['page']})" if entry.get("page") else ""
            section = f" [section={entry['section']}]" if entry.get("section") is not None else ""
            lines.append(f"{i}. {entry.get('title')}{page}{section}")
        return "\n".join(lines)

    def read_section(args: Dict[str, Any]) -> str:
        doc = str(args.get("doc") or "").strip()
        try:
            section = int(args.get("section"))
        except (TypeError, ValueError):
            raise ToolError("ต้องระบุ section (ได้จาก book_outline)")
        part = max(1, int(args.get("part") or 1))
        page = 6
        rows = searcher_for().section_chunks(doc_id=None, title=doc or None, section_id=section,
                                             offset=(part - 1) * page, limit=page + 1)
        has_more = len(rows) > page
        rows = rows[:page]
        if not rows:
            raise ToolError(f"ตอนที่ {section} ของ '{doc}' ไม่มี passage")
        tail = f"\n\nยังมีต่อ: เรียก read_section ด้วย part={part + 1}" if has_more else ""
        return _blocks(rows) + tail

    def ask_bookmind(args: Dict[str, Any]) -> str:
        question = str(args.get("question") or "").strip()
        if not question:
            raise ToolError("ต้องระบุ question")
        return ask(question)

    return [
        {"name": "search_books",
         "description": ("ค้นคลังหนังสือ/เอกสารของผู้ใช้ (hybrid keyword + semantic, reranked) "
                         "คืน passage พร้อม chunk_id สำหรับ read_book. ถ้าไม่ตรง ให้ค้นด้วยคำอื่นหรือแยกคำถาม"),
         "inputSchema": {"type": "object", "properties": {
             "query": {"type": "string", "description": "คำค้น (ภาษาใดก็ได้)"},
             "top_k": {"type": "integer", "minimum": 1, "maximum": MAX_RESULTS, "description": "จำนวน passage (ค่าเริ่ม 8)"},
             "doc": {"type": "string", "description": "จำกัดเฉพาะเล่มที่ชื่อมีข้อความนี้"},
             "category": {"type": "string", "description": "จำกัดเฉพาะหมวดนี้"},
             "year": {"type": "integer",
                       "description": "ปีของฉบับที่ต้องการ (ค.ศ. เช่น 2024 = พ.ศ. 2567) — ค่าเริ่มคือฉบับปัจจุบัน"},
             "include_superseded": {"type": "boolean",
                                   "description": "อนุญาตฉบับเก่าที่มีฉบับใหม่มาแทนด้วย"}},
             "required": ["query"]},
         "fn": _guarded(search_books)},
        {"name": "read_book",
         "description": "อ่านข้อความรอบ ๆ passage ที่เคยค้นเจอ (chunk_id จาก search_books) จากเล่มเดียวกันตามลำดับ",
         "inputSchema": {"type": "object", "properties": {
             "chunk_id": {"type": "integer", "description": "chunk_id ที่แสดงในผลค้น"},
             "before": {"type": "integer", "minimum": 0, "maximum": 5},
             "after": {"type": "integer", "minimum": 0, "maximum": 5}},
             "required": ["chunk_id"]},
         "fn": _guarded(read_book)},
        {"name": "list_books",
         "description": "รายชื่อเอกสารในคลัง (ชื่อ หมวด จำนวน passage doc_id)",
         "inputSchema": {"type": "object", "properties": {
             "filter": {"type": "string", "description": "ข้อความที่ต้องมีในชื่อหรือหมวด"}}},
         "fn": _guarded(list_books)},
        {"name": "book_outline",
         "description": "สารบัญของเล่ม (ชื่อบท หน้า section id สำหรับ read_section)",
         "inputSchema": {"type": "object", "properties": {
             "doc": {"type": "string", "description": "ส่วนหนึ่งของชื่อเล่ม"}},
             "required": ["doc"]},
         "fn": _guarded(book_outline)},
        {"name": "read_section",
         "description": "อ่านทีละตอนตาม section id จาก book_outline (6 passage ต่อครั้ง)",
         "inputSchema": {"type": "object", "properties": {
             "doc": {"type": "string", "description": "ส่วนหนึ่งของชื่อเล่ม"},
             "section": {"type": "integer"},
             "part": {"type": "integer", "minimum": 1, "description": "1 = ตอนแรก (ค่าเริ่ม)"}},
             "required": ["section"]},
         "fn": _guarded(read_section)},
        {"name": "ask_bookmind",
         "description": ("ถาม BookMind ให้ตอบเองพร้อมเลขอ้างอิง (ใช้ LLM ของ BookMind — ใช้เมื่อต้องการคำตอบสำเร็จรูป "
                         "ไม่ใช่แค่ passage) · ใช้เวลาหลายวินาที"),
         "inputSchema": {"type": "object", "properties": {
             "question": {"type": "string", "description": "คำถาม"}},
             "required": ["question"]},
         "fn": _guarded(ask_bookmind)},
    ]
