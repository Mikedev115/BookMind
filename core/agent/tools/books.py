"""
Tools ของคลังหนังสือ: search_books / read_book / list_books

RAG เป็น "tool ที่เรียกซ้ำได้" ไม่ใช่ขั้นตอนตายตัว: โมเดลค้น → อ่านผล → ค้นด้วยคำอื่น/อ่านบริบทรอบ passage
→ ค้นต่อ จนพอ แล้วค่อยตอบ. ชั้นนี้คุยกับ RAGSearcher ผ่าน API เดียว (search_detailed / get_chunk /
neighbors / list_documents) และไม่รู้จักโมเดล embedding/reranker/BM25 ที่อยู่ข้างใต้เลย
"""
from typing import Any, Dict, Optional

import config
from core.agent.tools.base import Tool, ToolContext, ToolResult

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


def _register(ctx: ToolContext, hit: Dict[str, Any]) -> int:
    return ctx.sources.add(
        hit["text"], score=hit.get("score", 0.0), title=hit.get("title") or "ไม่ระบุ",
        kind="book", key=f"chunk:{hit['id']}", extra={"chunk_id": hit["id"]},
    )


class SearchBooksTool(Tool):
    name = "search_books"
    description = (
        "Search the user's library of books and documents (hybrid keyword + semantic search, reranked). "
        "Returns numbered passages; cite them as [n]. Use short, specific queries. If the results do not answer "
        "the question, search again with different wording, or split a multi-part question into separate searches. "
        "Use read_book to see the text around a passage."
    )
    parameters = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "What to look for (any language)"},
            "top_k": {"type": "integer", "description": f"Maximum passages to return (default from settings, max {MAX_RESULTS})"},
        },
        "required": ["query"],
    }

    def guidance(self, args):
        return "Passages are the user's own material. Quote or paraphrase them faithfully and cite with [n]."

    def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        searcher, err = _searcher(ctx)
        if err:
            return err
        query = args["query"].strip()
        # สองค่าคนละหน้าที่: TOP_K_RETRIEVAL = ขนาดกองที่ค้นและจัดอันดับ · TOP_K_DISPLAY = จำนวนที่ส่งให้ LLM
        # (สไลเดอร์ในหน้า Settings เขียน top_k_display — ถ้าไม่ต่อค่านี้ ผู้ใช้หมุนแล้วไม่มีอะไรเกิดขึ้น)
        display_k = max(1, min(int(args.get("top_k") or config.TOP_K_DISPLAY), MAX_RESULTS))
        hits = searcher.search_detailed(query, top_k=max(display_k, config.TOP_K_RETRIEVAL))[:display_k]
        if not hits:
            return ToolResult(
                f"No passages found for '{query}'. Try different wording or a broader query.",
                title=f"ไม่พบผลลัพธ์: {query}",
            )
        blocks = []
        for h in hits:
            rank = _register(ctx, h)
            head = f"[{rank}] {h.get('title') or 'untitled'} (relevance {float(h.get('score', 0)):.2f})"
            blocks.append(f"{head}\n{_clip(h['text'])}" if ctx.sources.first_show(rank) else f"{head} — same passage as above, not repeated")
        return ToolResult(
            "\n\n---\n\n".join(blocks),
            title=f"พบ {len(hits)} ชิ้น: {query}",
            metadata={"num_results": len(hits)},
        )


class ReadBookTool(Tool):
    name = "read_book"
    description = (
        "Read the text surrounding a passage you already found, from the same document, in order. "
        "Pass the [n] of a passage returned by search_books. Use it when a passage is cut off or you need "
        "the surrounding context."
    )
    parameters = {
        "type": "object",
        "properties": {
            "source": {"type": "integer", "description": "The [n] number of an earlier passage"},
            "before": {"type": "integer", "description": "Passages to include before it (default 1, max 5)"},
            "after": {"type": "integer", "description": "Passages to include after it (default 1, max 5)"},
        },
        "required": ["source"],
    }

    def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        searcher, err = _searcher(ctx)
        if err:
            return err
        n = int(args["source"])
        src = ctx.sources.get(n)
        chunk_id: Optional[int] = (src or {}).get("extra", {}).get("chunk_id")
        if chunk_id is None:
            return ToolResult(
                f"[{n}] is not a library passage. Use the number of a passage returned by search_books.",
                title="ไม่ใช่ passage จากคลัง", error=True,
            )
        before = max(0, min(int(args.get("before", 1)), 5))
        after = max(0, min(int(args.get("after", 1)), 5))
        chunks = searcher.neighbors(chunk_id, before=before, after=after)
        if not chunks:
            return ToolResult(f"Nothing found around [{n}].", title="ไม่พบบริบท", error=True)
        blocks = []
        for c in chunks:
            rank = _register(ctx, c)
            mark = "  <- passage you asked about" if c["id"] == chunk_id else ""
            blocks.append(f"[{rank}]{mark}\n{_clip(c['text'])}" if ctx.sources.first_show(rank) else f"[{rank}]{mark} — same passage as above, not repeated")
        return ToolResult("\n\n---\n\n".join(blocks), title=f"อ่านบริบทรอบ [{n}] ({len(chunks)} ชิ้น)")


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
        lines = [
            f"- {d['title']}" + (f" [{d['category']}]" if d.get("category") else "") + f" — {d['chunks']} passages"
            for d in docs[:100]
        ]
        more = f"\n(+{len(docs) - 100} more; narrow with filter)" if len(docs) > 100 else ""
        return ToolResult(f"{len(docs)} documents:\n" + "\n".join(lines) + more, title=f"รายการเอกสาร {len(docs)} รายการ")
