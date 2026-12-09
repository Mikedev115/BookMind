"""`bookmind books` — look at the library without calling any LLM.

list / outline / read work against the index directly (or against a running service
with --url). They are what an external agent does with the library when it has its own
model and only needs the passages.
"""
from bookmind.cli import common


def _searcher(args):
    """A Searcher: over HTTP when a service is up, in-process otherwise (--local forces in-process)."""
    url = "" if getattr(args, "local", False) else common.service_url(args)
    if url:
        from bookmind.rag.remote import RemoteSearcher

        searcher = RemoteSearcher(url)
        searcher.load_index()          # raises FileNotFoundError when the service has no index
        return searcher
    from bookmind.api.chat_service import chat_service

    return chat_service.get_searcher()   # one lazy in-process searcher, shared with the rest


def _no_index() -> int:
    print("ยังไม่มี index — สร้างด้วย `bookmind index` ก่อน")
    return 3


def run(args) -> int:
    command = getattr(args, "books_command", None)
    if command == "list":
        return _list(args)
    if command == "outline":
        return _outline(args)
    if command == "read":
        return _read(args)
    print("ใช้: bookmind books list | outline <เล่ม> | read <chunk_id>")
    return 2


def _list(args) -> int:
    try:
        searcher = _searcher(args)
        docs = searcher.list_documents()
    except FileNotFoundError:
        return _no_index()
    needle = (getattr(args, "filter", None) or "").strip().casefold()
    if needle:
        docs = [d for d in docs if needle in (str(d.get("title") or "") + " " + str(d.get("category") or "")).casefold()]
    if not docs:
        print("ไม่พบเอกสารในคลัง")
        return 0
    for d in docs:
        category = f" [{d['category']}]" if d.get("category") else ""
        print(f"{d.get('doc_id') or '-'}\t{d['title']}{category}\t{d['chunks']} passages")
    print(f"รวม {len(docs)} เอกสาร")
    return 0


def _outline(args) -> int:
    try:
        searcher = _searcher(args)
        entries = searcher.outline(title=args.doc)
    except FileNotFoundError:
        return _no_index()
    if not entries:
        print(f"ไม่พบสารบัญของ '{args.doc}'")
        return 0
    for i, entry in enumerate(entries, 1):
        page = f" (หน้า {entry['page']})" if entry.get("page") else ""
        section = f" [section={entry['section']}]" if entry.get("section") is not None else ""
        print(f"{i}. {entry.get('title')}{page}{section}")
    return 0


def _read(args) -> int:
    try:
        searcher = _searcher(args)
        chunks = searcher.neighbors(args.chunk_id, before=args.before, after=args.after)
    except FileNotFoundError:
        return _no_index()
    if not chunks:
        print(f"ไม่พบ passage รอบ chunk {args.chunk_id}")
        return 0
    for chunk in chunks:
        mark = "  ←" if chunk["id"] == args.chunk_id else ""
        head = f"[{chunk['id']}] {chunk.get('title')}" + (f" · {chunk['heading']}" if chunk.get("heading") else "")
        print(f"{head}{mark}")
        print(chunk["text"])
        print()
    return 0
