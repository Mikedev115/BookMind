"""
Tools ของคลังหนังสือ: search_books / read_book / list_books

RAG เป็น "tool ที่เรียกซ้ำได้" ไม่ใช่ขั้นตอนตายตัว: โมเดลค้น → อ่านผล → ค้นด้วยคำอื่น/อ่านบริบทรอบ passage
→ ค้นต่อ จนพอ แล้วค่อยตอบ. ชั้นนี้คุยกับ RAGSearcher ผ่าน API เดียว (search_detailed / get_chunk /
neighbors / list_documents) และไม่รู้จักโมเดล embedding/reranker/BM25 ที่อยู่ข้างใต้เลย
"""
from typing import Any, Dict, Optional

from bookmind import config
from bookmind.platform import editions
from bookmind.tools.base import SourceRegistry, Tool, ToolContext, ToolResult

SNIPPET_CHARS = 1200
MAX_RESULTS = 15
NO_INDEX = (
    "The library has no index yet (no documents have been uploaded or indexed). "
    "Tell the user the library is empty; do not invent library content."
)


def _searcher(ctx: ToolContext):
    """คืน (searcher, error_result) — อย่างใดอย่างหนึ่งเป็น None"""
    if ctx.get_searcher is None:
        return None, ToolResult("The library search is not available.", title="ค้นคลังไม่ได้", error=True)
    try:
        return ctx.get_searcher(), None
    except FileNotFoundError:
        return None, ToolResult(NO_INDEX, title="ยังไม่มี index", error=True)
    except Exception as e:  # IndexMismatchError ฯลฯ — บอกข้อความจริงให้โมเดลส่งต่อให้ผู้ใช้
        return None, ToolResult(f"The library index cannot be opened: {e}", title="เปิด index ไม่สำเร็จ", error=True)


def _clip(text: str) -> str:
    return text if len(text) <= SNIPPET_CHARS else text[:SNIPPET_CHARS] + "…"


def _resolve_titles(searcher, hint):
    """(titles, error_result) for a document hint typed by the model."""
    hint = (hint or "").strip()
    if not hint:
        return None, None
    try:
        docs = searcher.list_documents()
    except Exception as e:
        return None, ToolResult(f"The library could not be listed: {e}", title="เปิดคลังไม่ได้", error=True)
    folded = hint.casefold()
    match = [d for d in docs if folded in (d.get("title") or "").casefold()]
    if match:
        return [d["title"] for d in match], None
    known = ", ".join(d.get("title") or "-" for d in docs[:5]) or "none"
    return None, ToolResult(
        f"No document title contains '{hint}'. Titles available (first 5): {known}. "
        "Use list_books to see them all.",
        title="ไม่พบเล่มนี้", error=True)


def _register(ctx: ToolContext, hit: Dict[str, Any]) -> int:
    return ctx.sources.add(
        hit["text"], score=hit.get("score", 0.0), title=hit.get("title") or "ไม่ระบุ",
        kind="book", key=SourceRegistry.chunk_key(hit["id"]), extra={"chunk_id": hit["id"]},
    )


class SearchBooksTool(Tool):
    name = "search_books"
    description = (
        "Search the user's library of books and documents (hybrid keyword + semantic search, reranked). "
        "Returns numbered passages; cite them as [n]. Use short, specific queries. If the results do not answer "
        "the question, search again with different wording, or split a multi-part question into separate searches. "
        "Use read_book to see the text around a passage. "
        "When a document has several editions, the current one is returned and the source line says which "
        "edition it is; ask for an older year only when the user is asking about that year."
    )
    parameters = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "What to look for (any language)"},
            "top_k": {"type": "integer", "description": f"Maximum passages to return (default from settings, max {MAX_RESULTS})"},
            "doc": {"type": "string", "description": "Optional: only search this book (part of its title)."},
            "category": {"type": "string", "description": "Optional: only search this category."},
            "year": {"type": "integer",
                     "description": "Optional: a specific edition year (ค.ศ., e.g. 2024 for พ.ศ. 2567). "
                                    "Default: the current edition of each document."},
            "include_superseded": {"type": "boolean",
                                  "description": "Optional: also allow editions that a newer year replaced."},
        },
        "required": ["query"],
    }

    def guidance(self, args):
        return ("Passages are the user's own material. Quote or paraphrase them faithfully and cite with [n]. "
                "If a passage belongs to an older edition, say which year it is.")

    def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        searcher, err = _searcher(ctx)
        if err:
            return err
        query = args["query"].strip()
        titles, docs_err = _resolve_titles(searcher, args.get("doc"))
        if docs_err:
            return docs_err
        category = (args.get("category") or "").strip()
        # สองค่าคนละหน้าที่: TOP_K_RETRIEVAL = ขนาดกองที่ค้นและจัดอันดับ · TOP_K_DISPLAY = จำนวนที่ส่งให้ LLM
        # (สไลเดอร์ในหน้า Settings เขียน top_k_display — ถ้าไม่ต่อค่านี้ ผู้ใช้หมุนแล้วไม่มีอะไรเกิดขึ้น)
        display_k = max(1, min(int(args.get("top_k") or config.TOP_K_DISPLAY), MAX_RESULTS))
        try:
            year = int(args["year"]) if args.get("year") not in (None, "") else None
        except (TypeError, ValueError):
            return ToolResult("year must be an integer year, e.g. 2024.", title="year ไม่ถูกต้อง", error=True)
        hits = searcher.search_detailed(
            query, top_k=max(display_k, config.TOP_K_RETRIEVAL), titles=titles,
            categories=[category] if category else None, year=year,
            include_superseded=bool(args.get("include_superseded")),
        )[:display_k]
        if not hits:
            where = " in the documents you filtered to" if (titles or category) else ""
            return ToolResult(
                f"No passages found for '{query}'{where}. Try different wording, a broader query, "
                "or drop the doc/category filter.",
                title=f"ไม่พบผลลัพธ์: {query}",
            )
        blocks = []
        for h in hits:
            rank = _register(ctx, h)
            # chunk_id = id ถาวรของ passage ในคลัง: โมเดลส่งค่านี้ให้ read_book ได้โดยไม่ต้องพึ่ง [n] ของ run
            head = f"[{rank}] {h.get('title') or 'untitled'} (relevance {float(h.get('score', 0)):.2f}, chunk_id={h['id']})"
            if h.get("edition_label"):
                head += f" · {h['edition_label']}"
            blocks.append(f"{head}\n{_clip(h['text'])}" if ctx.sources.first_show(rank) else f"{head} — same passage as above, not repeated")
        warning = editions.validity_warning(hits)
        body = "\n\n---\n\n".join(blocks)
        if warning:
            body = f"⚠ {warning}\n\n{body}"
        return ToolResult(
            body,
            title=f"พบ {len(hits)} ชิ้น: {query}",
            metadata={"num_results": len(hits), "warning": warning},
        )


def _read_target(args: Dict[str, Any], ctx: ToolContext) -> "tuple[int, str, Optional[ToolResult]]":
    """(chunk_id, ป้ายไว้บอกในข้อความ, error) — chunk_id คือพารามิเตอร์หลัก; source ([n]) เป็น alias เดิม

    alias ยังทำงานเหมือนเดิมเป๊ะ (ผ่าน ctx.sources) เพื่อให้ transcript เก่าและ prompt ที่ยังพูดว่า [n] ใช้ได้
    แต่ทางใหม่ไม่ต้องมี run state เลย: chunk_id มาจากผลของ tool ตรง ๆ"""
    raw = args.get("chunk_id")
    if raw not in (None, ""):
        try:
            return int(raw), f"chunk_id {raw}", None
        except (TypeError, ValueError):
            return 0, "", ToolResult("'chunk_id' must be an integer shown with a passage.",
                                      title="chunk_id ไม่ถูกต้อง", error=True)
    try:
        n = int(args.get("source"))
    except (TypeError, ValueError):
        return 0, "", ToolResult(
            "Pass chunk_id (the id shown with a passage) or source (the [n] of an earlier passage).",
            title="ต้องระบุ passage", error=True)
    chunk_id = (ctx.sources.get(n) or {}).get("extra", {}).get("chunk_id")
    if chunk_id is None:
        return 0, "", ToolResult(
            f"[{n}] is not a library passage. Pass the chunk_id of a passage returned by search_books.",
            title="ไม่ใช่ passage จากคลัง", error=True)
    return int(chunk_id), f"[{n}]", None


class ReadBookTool(Tool):
    name = "read_book"
    description = (
        "Read the text surrounding a passage you already found, from the same document, in order. "
        "Pass the chunk_id shown with a passage by search_books, read_section or book_outline. Use it when "
        "a passage is cut off or you need the surrounding context."
    )
    parameters = {
        "type": "object",
        "properties": {
            "chunk_id": {"type": "integer", "description": "The chunk_id shown with a passage"},
            "source": {"type": "integer", "description": "Alias for chunk_id: the [n] number of an earlier passage"},
            "before": {"type": "integer", "description": "Passages to include before it (default 1, max 5)"},
            "after": {"type": "integer", "description": "Passages to include after it (default 1, max 5)"},
        },
    }

    def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        searcher, err = _searcher(ctx)
        if err:
            return err
        chunk_id, label, err = _read_target(args, ctx)
        if err:
            return err
        before = max(0, min(int(args.get("before", 1)), 5))
        after = max(0, min(int(args.get("after", 1)), 5))
        chunks = searcher.neighbors(chunk_id, before=before, after=after)
        if not chunks:
            return ToolResult(f"Nothing found around {label}.", title="ไม่พบบริบท", error=True)
        items = [(c, _register(ctx, c)) for c in chunks]
        if ctx.sources.rank_of_chunk(chunk_id) is None:
            # searcher ที่ไม่คืน chunk ที่ขอมาเอง — ลงทะเบียนเพิ่มเพื่อให้ passage ที่ถูกถามมี [n] จริง
            asked = searcher.get_chunk(chunk_id)
            if asked is None:
                return ToolResult(f"{label} is not a passage in the library index.", title="ไม่พบ passage", error=True)
            items.append((asked, _register(ctx, asked)))
        blocks = []
        for c, rank in items:
            mark = "  <- passage you asked about" if c["id"] == chunk_id else ""
            head = f"[{rank}] · chunk_id={c['id']}{mark}"
            blocks.append(f"{head}\n{_clip(c['text'])}" if ctx.sources.first_show(rank) else f"{head} — same passage as above, not repeated")
        rank = ctx.sources.rank_of_chunk(chunk_id)
        return ToolResult("\n\n---\n\n".join(blocks), title=f"อ่านบริบทรอบ [{rank}] ({len(chunks)} ชิ้น)")


class ListBooksTool(Tool):
    name = "list_books"
    description = (
        "List the documents in the user's library (title, category, number of passages). "
        "Use it when the user asks what is available, or to find the exact title before searching."
    )
    parameters = {
        "type": "object",
        "properties": {
            "filter": {"type": "string", "description": "Optional text the title or category must contain"},
        },
    }

    def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        searcher, err = _searcher(ctx)
        if err:
            return err
        docs = searcher.list_documents()
        needle = (args.get("filter") or "").strip().lower()
        if needle:
            docs = [d for d in docs if needle in (d.get("title", "") + " " + (d.get("category") or "")).lower()]
        if not docs:
            return ToolResult("No matching documents in the library.", title="ไม่พบเอกสาร")
        lines = []
        for d in docs[:100]:
            label = editions.edition_label(d.get("year"), str(d.get("edition_status") or "unknown"))
            extra = f" · {label}" if label else " · ไม่ระบุปี"
            lines.append(f"- {d['title']}" + (f" [{d['category']}]" if d.get("category") else "")
                         + f" — {d['chunks']} passages" + extra)
        more = f"\n(+{len(docs) - 100} more; narrow with filter)" if len(docs) > 100 else ""
        return ToolResult(f"{len(docs)} documents:\n" + "\n".join(lines) + more, title=f"รายการเอกสาร {len(docs)} รายการ")


class BookOutlineTool(Tool):
    name = "book_outline"
    description = (
        "Show the table of contents of one document: chapter titles, page numbers and the section id "
        "used by read_section. Use it when the question is about a chapter, or when search results "
        "look fragmented — instead of guessing more search terms."
    )
    parameters = {
        "type": "object",
        "properties": {"doc": {"type": "string", "description": "Part of the document title"}},
        "required": ["doc"],
    }

    def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        searcher, err = _searcher(ctx)
        if err:
            return err
        hint = (args.get("doc") or "").strip()
        if not hint:
            return ToolResult("Which document? Pass part of its title.", title="ต้องระบุเล่ม", error=True)
        try:
            entries = searcher.outline(title=hint)
        except Exception as e:
            return ToolResult(f"The outline could not be read: {e}", title="อ่านสารบัญไม่ได้", error=True)
        if not entries:
            return ToolResult(
                f"No outline is stored for '{hint}'. Use search_books to find passages in it, "
                "or read_book around a passage you already have.",
                title="ไม่มีสารบัญ")
        lines = []
        for i, entry in enumerate(entries[:200]):
            page = f" (page {entry.get('page')})" if entry.get("page") else ""
            section = entry.get("section")
            tag = f" [section={section}]" if section is not None else ""
            # สารบัญคือหัวข้อ ไม่ใช่ passage: มี chunk_id ก็ต่อให้ (ปกติตัวอ่านต่อคือ read_section ตาม section)
            chunk = entry.get("id")
            chunk_tag = f" chunk_id={chunk}" if chunk is not None else ""
            lines.append(f"{i + 1}. {entry.get('title')}{page}{tag}{chunk_tag}")
        if len(entries) > 200:
            lines.append(f"(+{len(entries) - 200} more headings not shown)")
        with_section = sum(1 for e in entries if e.get("section") is not None)
        return ToolResult("\n".join(lines), title=f"สารบัญ {len(entries)} หัวข้อ",
                          metadata={"headings": len(entries), "with_section": with_section})


SECTION_PAGE = 6


class ReadSectionTool(Tool):
    name = "read_section"
    description = (
        f"Read one section of a document in order, {SECTION_PAGE} passages at a time. Take the section id "
        "from book_outline (or from a search result). Returns numbered passages to cite as [n]; "
        "ask for part 2, 3 ... to continue reading."
    )
    parameters = {
        "type": "object",
        "properties": {
            "doc": {"type": "string", "description": "Part of the document title"},
            "section": {"type": "integer", "description": "Section id from book_outline"},
            "part": {"type": "integer", "description": "1 = first passages of the section (default 1)"},
        },
        "required": ["doc", "section"],
    }

    def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        searcher, err = _searcher(ctx)
        if err:
            return err
        hint = (args.get("doc") or "").strip()
        try:
            section = int(args.get("section"))
        except (TypeError, ValueError):
            return ToolResult("'section' must be an integer from book_outline.", title="section ไม่ถูกต้อง", error=True)
        part = max(1, int(args.get("part") or 1))
        chunks = searcher.section_chunks(title=hint, section_id=section,
                                         offset=(part - 1) * SECTION_PAGE, limit=SECTION_PAGE + 1)
        has_more = len(chunks) > SECTION_PAGE
        chunks = chunks[:SECTION_PAGE]
        if not chunks:
            return ToolResult(
                f"Section {section} of '{hint}' has no passages. Use book_outline to get a valid section id.",
                title="ไม่พบตอนนี้", error=True)
        blocks = []
        for chunk in chunks:
            rank = _register(ctx, chunk)
            heading = f" · {chunk.get('heading')}" if chunk.get("heading") else ""
            head = f"[{rank}] {chunk.get('title')}{heading} · chunk_id={chunk['id']}"
            blocks.append(f"{head}\n{_clip(chunk['text'])}" if ctx.sources.first_show(rank)
                          else f"{head} — same passage as above, not repeated")
        tail = f"\n\nMore in this section: call read_section with part={part + 1}." if has_more else ""
        return ToolResult("\n\n---\n\n".join(blocks) + tail, title=f"อ่านตอนที่ {section} (ส่วน {part})")
