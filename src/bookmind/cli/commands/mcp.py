"""`bookmind mcp` — the MCP server an external agent launches.

stdio by default. The tools talk to a running `bookmind serve` over HTTP, because that
process owns the Qdrant store; `--local` runs the library in this process instead, for a
machine where no service is up (and remembers that local mode is single-owner).
"""
from types import SimpleNamespace

from bookmind.cli import common


def _local_ask(question: str) -> str:
    from bookmind.cli.commands.ask import _local

    answer, _sources, _meta = _local(SimpleNamespace(provider=None, model=None, local=True), question, [])
    return answer or "BookMind ไม่ได้ข้อความตอบกลับ"


def run(args) -> int:
    from bookmind import mcp
    from bookmind.mcp.server import serve
    from bookmind.mcp.tools import build_tools

    url = "" if getattr(args, "local", False) else common.service_url(args)
    if url:
        from bookmind.rag.remote import RemoteSearcher

        searcher = RemoteSearcher(url)

        def searcher_for():
            return searcher

        def ask(question: str) -> str:
            result = common.post_json(url + "/v1/ask", {"query": question}, timeout=1800)
            return result.get("answer") or ""
    else:
        from bookmind.api.chat_service import chat_service

        def searcher_for():
            return chat_service.get_searcher()   # FileNotFoundError -> a readable tool error

        def ask(question: str) -> str:
            return _local_ask(question)

    tools = build_tools(searcher_for, ask)
    where = f"service {url}" if url else "in-process (local)"
    print(f"[mcp] bookmind · {where}", file=__import__("sys").stderr)
    return serve(tools)
