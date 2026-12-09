"""The /v1 surface: what another agent (or a script) uses without running BookMind's agent.

Three rules decide what belongs here:

* a search returns passages, never an answer — `/v1/search` must not call an LLM, or the
  cost of one external question becomes unpredictable;
* the process that owns the store is the only writer — rebuilding the index goes through
  `POST /v1/admin/index`, never through a second process opening the Qdrant folder;
* every response is JSON with stable names (`chunk_id`, `doc_id`), because an external
  agent keeps those ids across calls and cannot use BookMind's in-run `[n]` numbers.
"""
import time
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel

from bookmind import config

router = APIRouter()


def _public(row: Dict[str, Any]) -> Dict[str, Any]:
    """One passage as an outside caller sees it: the id is `chunk_id`, the name it keeps
    across calls. The in-process `id` is renamed here, in one place, not in every route."""
    out = dict(row)
    out["chunk_id"] = out.pop("id", out.get("chunk_id"))
    return out


def _searcher():
    """The service's own searcher; 503 with a message the person can act on when there is none."""
    from bookmind.api.chat_service import chat_service

    try:
        return chat_service.get_searcher()
    except FileNotFoundError:
        raise HTTPException(503, "ยังไม่มี index — สร้างด้วย `bookmind index` ก่อน")
    except Exception as e:  # noqa: BLE001 - mismatch/no-collection are all "the index is not usable"
        raise HTTPException(503, f"index ใช้งานไม่ได้: {type(e).__name__}: {e}")


# ── shapes ───────────────────────────────────────────────────────────────────
class IndexRequest(BaseModel):
    force: bool = False
    source: Optional[str] = None


class SearchRequest(BaseModel):
    query: str
    k: int = 8
    doc: Optional[str] = None          # part of a document title
    category: Optional[str] = None
    doc_ids: Optional[List[int]] = None
    year: Optional[int] = None         # a specific edition year (ค.ศ.); default: the current edition
    include_superseded: bool = False   # also allow editions a newer year replaced
    include_expired: bool = False      # also allow documents whose valid_to has passed


class AskRequest(BaseModel):
    query: str
    provider: Optional[str] = None
    model: Optional[str] = None
    persona_id: str = "default"
    chat_id: Optional[str] = None
    session: Optional[str] = None      # MCP clients pass a session id; same thing as chat_id
    history: List[Dict[str, str]] = []  # [{role, content}] from an earlier call, oldest first
    stream: bool = False


# ── health and maintenance ───────────────────────────────────────────────────
@router.get("/health")
async def health():
    from bookmind.api.chat_service import chat_service
    from bookmind.rag.index_meta import IndexPaths, read_meta

    paths = IndexPaths(config.STORAGE_DIR, config.INDEX_NAME)
    meta = read_meta(paths) or {}
    info: Dict[str, Any] = {
        "ok": True,
        "version": "6.0.0",
        "store": (meta.get("store") or {}).get("kind"),
        "collection": (meta.get("store") or {}).get("collection"),
        "chunks": meta.get("chunks"),
        "embedder": (meta.get("embedding") or {}).get("model"),
        "index": False,
    }
    try:
        chat_service.get_searcher()
        info["index"] = True
    except Exception as e:  # noqa: BLE001 - health reports, it does not fail
        info["error"] = f"{type(e).__name__}: {e}"
    return info


@router.post("/v1/admin/index")
async def rebuild_index(body: IndexRequest):
    """Build or rebuild the index inside the process that holds the store."""
    def work():
        from bookmind.api.chat_service import chat_service
        from bookmind.cli.commands.index import _drop
        from bookmind.rag.creator import RAGCreator
        from bookmind.rag.index_meta import IndexPaths

        paths = IndexPaths(config.STORAGE_DIR, config.INDEX_NAME)
        source = body.source or f"{config.DATA_DIR}/uploads"
        if body.force:
            _drop(paths)
        ok = RAGCreator().build_and_save(source_path=source, register=True)
        return {"ok": bool(ok), "reloaded": chat_service.reload_searcher(),
                "message": "สร้าง index แล้ว" if ok else "ไม่มีอะไรให้ทำ index (ไม่พบไฟล์หรือไม่มีข้อความ)"}

    return await run_in_threadpool(work)


# ── retrieval ────────────────────────────────────────────────────────────────
@router.post("/v1/search")
async def search(body: SearchRequest):
    query = body.query.strip()
    if not query:
        raise HTTPException(400, "ต้องระบุ query")
    started = time.time()

    def work():
        searcher = _searcher()
        hits = searcher.search_detailed(
            query,
            top_k=max(1, min(int(body.k or 8), 30)),
            titles=[body.doc] if body.doc else None,
            categories=[body.category] if body.category else None,
            doc_ids=body.doc_ids,
            year=body.year,
            include_superseded=bool(body.include_superseded),
            include_expired=bool(body.include_expired),
        )
        from bookmind.platform import editions

        return {"hits": [_public(h) for h in hits],
                "warning": editions.validity_warning(hits),
                "took_ms": int((time.time() - started) * 1000)}

    try:
        return await run_in_threadpool(work)
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, f"ค้นไม่สำเร็จ: {type(e).__name__}: {e}")


@router.get("/v1/books")
async def books(filter: str = ""):
    def work():
        from bookmind.platform import editions

        docs = _searcher().list_documents()
        needle = filter.strip().casefold()
        if needle:
            docs = [d for d in docs
                    if needle in (str(d.get("title") or "") + " " + str(d.get("category") or "")).casefold()]
        for doc in docs:
            doc["edition_label"] = editions.edition_label(doc.get("year"),
                                                          str(doc.get("edition_status") or "unknown"))
        return {"books": docs}

    return await run_in_threadpool(work)


@router.get("/v1/outline")
async def outline(doc_id: Optional[int] = None, title: Optional[str] = None):
    if doc_id is None and not title:
        raise HTTPException(400, "ต้องระบุ doc_id หรือ title")
    return await run_in_threadpool(lambda: {"entries": _searcher().outline(doc_id=doc_id, title=title)})


@router.get("/v1/section")
async def section(doc_id: Optional[int] = None, title: Optional[str] = None, section: int = None,
                  offset: int = 0, limit: int = 6):
    if section is None:
        raise HTTPException(400, "ต้องระบุ section")
    return await run_in_threadpool(lambda: {
        "chunks": [_public(c) for c in _searcher().section_chunks(
            doc_id=doc_id, title=title, section_id=section,
            offset=max(0, offset), limit=max(1, min(limit, 50)))]})


@router.get("/v1/chunks/{chunk_id}")
async def chunks(chunk_id: int, before: int = 1, after: int = 1):
    def work():
        searcher = _searcher()
        rows = searcher.neighbors(chunk_id, before=max(0, min(before, 5)), after=max(0, min(after, 5)))
        if not rows:
            chunk = searcher.get_chunk(chunk_id)
            if chunk is None:
                raise HTTPException(404, f"ไม่พบ chunk {chunk_id}")
            rows = [chunk]
        return {"chunks": [_public(c) for c in rows]}

    try:
        return await run_in_threadpool(work)
    except HTTPException:
        raise


# ── the agent itself (optional for external callers) ─────────────────────────
@router.post("/v1/ask")
async def ask(body: AskRequest):
    """The full BookMind answer. Costs an LLM call; retrieval-only callers use /v1/search."""
    from bookmind.api.routes.chat import _default_provider_model

    query = body.query.strip()
    if not query:
        raise HTTPException(400, "ต้องระบุ query")
    provider, model = _default_provider_model(body.provider, body.model)
    chat_id = body.chat_id or body.session

    if body.stream:
        from sse_starlette.sse import EventSourceResponse

        from bookmind.api.sse_handlers import agent_event_generator

        return EventSourceResponse(agent_event_generator(
            query, provider, model, chat_id, body.persona_id, None, None, False))

    try:
        return await run_in_threadpool(lambda: _agent_answer(query, provider, model, body.history,
                                                             body.persona_id, chat_id))
    except RuntimeError as e:
        raise HTTPException(502, str(e))


def _agent_answer(query: str, provider: Optional[str], model: Optional[str], history=None,
                  persona_id: str = "default", chat_id: Optional[str] = None) -> Dict[str, Any]:
    """Run BookMind's own agent in this process and collect the answer (blocking)."""
    from bookmind.agent.runner import run_agent
    from bookmind.api.chat_service import chat_service

    parts: List[str] = []
    sources: List[Dict[str, Any]] = []
    usage: Dict[str, Any] = {}
    steps = 0
    for event in run_agent(query, chat_history=history or None, provider=provider, model=model,
                           persona_id=persona_id, chat_id=chat_id,
                           get_searcher=chat_service.get_searcher):
        kind = event.get("type")
        if kind == "token":
            parts.append(event.get("text") or "")
        elif kind == "sources":
            sources = event.get("sources") or []
        elif kind == "done":
            usage, steps = event.get("usage") or {}, int(event.get("steps") or 0)
        elif kind == "error":
            raise RuntimeError(event.get("message") or "เอเจนตอบไม่สำเร็จ")
    return {"answer": "".join(parts).strip(), "sources": sources, "usage": usage, "steps": steps}


# ── MCP over HTTP ────────────────────────────────────────────────────────────
_MCP_TOOLS: Optional[List[Dict[str, Any]]] = None


def _mcp_tools():
    global _MCP_TOOLS
    if _MCP_TOOLS is None:
        from bookmind.api.chat_service import chat_service
        from bookmind.mcp.tools import build_tools

        def ask(question: str) -> str:
            return _agent_answer(question, None, None).get("answer") or ""

        _MCP_TOOLS = build_tools(lambda: chat_service.get_searcher(), ask)
    return _MCP_TOOLS


@router.post("/mcp")
async def mcp_endpoint(request: Request):
    """JSON-RPC over HTTP: a client that speaks Streamable-HTTP (POST, no SSE) uses this."""
    from bookmind.mcp.server import handle_http

    body = await request.json()
    reply = await run_in_threadpool(lambda: handle_http(body, _mcp_tools()))
    if reply is None:
        return Response(status_code=204)
    return reply
