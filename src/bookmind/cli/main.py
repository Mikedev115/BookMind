"""`bookmind` — one command for the library, the agent and the MCP server.

Handlers are imported only when their command runs: `bookmind --help` must answer
in milliseconds on a machine where torch and the RAG models are installed.
"""
import argparse
import importlib
import sys

from bookmind import __version__

# command -> "module:function"
HANDLERS = {
    "index": "bookmind.cli.commands.index:run",
    "serve": "bookmind.cli.commands.serve:run",
    "ask": "bookmind.cli.commands.ask:run",
    "chat": "bookmind.cli.commands.chat:run",
    "books": "bookmind.cli.commands.books:run",
    "mcp": "bookmind.cli.commands.mcp:run",
    "doctor": "bookmind.cli.commands.doctor:run",
    "eval": "bookmind.cli.commands.eval:run",
}


def _add_source_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--url", metavar="URL", help="ใช้ service ที่รันอยู่ที่ URL นี้ (ค่าเริ่มตรวจ 127.0.0.1:8081 เอง)")
    parser.add_argument("--local", action="store_true", help="โหลด index ในโปรเซสนี้ ไม่ผ่าน service")


def _add_model_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--provider", help="ผู้ให้บริการ LLM (ค่าเริ่มจาก Settings)")
    parser.add_argument("--model", help="ชื่อโมเดล (ค่าเริ่มจาก Settings)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bookmind",
        description="ถามคลังหนังสือของตัวเองด้วยเอเจนที่เรียกเครื่องมือเอง · ค้น/อ่านผ่าน CLI, HTTP และ MCP",
    )
    parser.add_argument("--version", action="version", version=f"bookmind {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="<คำสั่ง>")

    p = sub.add_parser("index", help="สร้าง/rebuild index จากเอกสารในคลัง")
    p.add_argument("--force", action="store_true", help="ลบ index เดิมแล้วสร้างใหม่")
    p.add_argument("--source", metavar="DIR", help="อ่านไฟล์จากโฟลเดอร์นี้แทน data/uploads")
    p.add_argument("--via", metavar="URL", help="ส่งงานให้ service ที่ถือ index อยู่ทำ (จำเป็นเมื่อ serve เปิดอยู่)")

    p = sub.add_parser("serve", help="เปิด service: เจ้าของ index + เว็บ + /v1 + POST /mcp")
    p.add_argument("--host", default="127.0.0.1", help="ที่อยู่ที่ฟัง (ค่าเริ่ม 127.0.0.1)")
    p.add_argument("--port", type=int, default=8081, help="พอร์ต (ค่าเริ่ม 8081)")

    p = sub.add_parser("ask", help="ถามคำถามเดียวแล้วจบ")
    p.add_argument("query", help="คำถาม")
    p.add_argument("--json", action="store_true", help="พิมพ์ JSON {answer, sources, steps, usage}")
    _add_source_flags(p)
    _add_model_flags(p)

    p = sub.add_parser("chat", help="คุยต่อเนื่องในเทอร์มินัล (จบด้วย /exit)")
    _add_source_flags(p)
    _add_model_flags(p)

    p = sub.add_parser("books", help="ดูคลังโดยไม่เรียก LLM")
    books_sub = p.add_subparsers(dest="books_command", metavar="<คำสั่ง>")
    b = books_sub.add_parser("list", help="รายชื่อเอกสารในคลัง")
    b.add_argument("filter", nargs="?", help="ข้อความที่ต้องมีในชื่อหรือหมวด")
    b2 = books_sub.add_parser("outline", help="สารบัญของเล่ม")
    b2.add_argument("doc", help="ส่วนหนึ่งของชื่อเล่ม")
    b3 = books_sub.add_parser("read", help="อ่าน passage รอบ ๆ chunk หนึ่ง")
    b3.add_argument("chunk_id", type=int, help="chunk_id จากผลค้น")
    b3.add_argument("--before", type=int, default=1)
    b3.add_argument("--after", type=int, default=1)
    for child in (b, b2, b3):          # flags go after the sub-command: `bookmind books list --url ...`
        _add_source_flags(child)

    p = sub.add_parser("mcp", help="เปิด MCP server ให้เอเจนภายนอก (stdio หรือ HTTP)")
    p.add_argument("--stdio", action="store_true", help="พูด JSON-RPC ทาง stdin/stdout (ค่าเริ่ม)")
    _add_source_flags(p)

    sub.add_parser("doctor", help="ตรวจ index/store/โมเดล/provider ว่าพร้อมไหม")

    p = sub.add_parser("eval", help="วัดคุณภาพ retrieval / parser")
    p.add_argument("suite", choices=["retrieval", "parsers", "sweep"], help="ชุดที่จะวัด")
    p.add_argument("rest", nargs=argparse.REMAINDER, help="อาร์กิวเมนต์ของชุดวัด")

    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return 2
    target = HANDLERS.get(args.command)
    if target is None:
        parser.error(f"ไม่รู้จักคำสั่ง {args.command}")
    module_name, func_name = target.split(":")
    module = importlib.import_module(module_name)
    try:
        return int(getattr(module, func_name)(args) or 0)
    except Exception as e:  # noqa: BLE001 - one plain line instead of a traceback the person cannot read
        # Imported here, not at the top: `bookmind --help` must not pay for qdrant_client.
        from bookmind.rag.stores.qdrant import StoreLocked

        if isinstance(e, StoreLocked):
            print(str(e))
            return 1
        raise


if __name__ == "__main__":
    sys.exit(main())
