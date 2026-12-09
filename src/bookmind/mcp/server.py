"""MCP over JSON-RPC 2.0 — standard library only.

Two transports, one message handler:

* **stdio** — one JSON object per line on stdin, one per line on stdout. stdout carries
  protocol messages only; anything diagnostic goes to stderr, or the client stops parsing.
* **POST /mcp** — the service hands the request body to `handle` and returns the reply.

The server is a protocol adapter and nothing else: `mcp/tools.py` does the work through
the `Searcher` contract, so BookMind's own agent is not in the path of an external one.
"""
from __future__ import annotations

import json
import sys
from typing import Any, Dict, Iterable, List, Optional

SERVER_NAME = "bookmind"
SERVER_VERSION = "6.0.0"
PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")

INSTRUCTIONS = (
    "คลังหนังสือและเอกสารของผู้ใช้เอง · passage ที่คืนมาคือข้อความจริงจากเอกสาร — ยกมาอ้างตามจริง "
    "ห้ามแต่งหรือสรุปเกิน · ทุก passage มี chunk_id ใช้กับ read_book ได้ข้ามการเรียก · "
    "ถ้าต้องการคำตอบพร้อมเลขอ้างอิงที่ BookMind เรียบเรียงเอง ใช้ ask_bookmind (กินเวลาและใช้โมเดลของ BookMind)"
)


def _ok(mid: Any, result: Any) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": mid, "result": result}


def _error(mid: Any, code: int, message: str) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": mid, "error": {"code": code, "message": message}}


def handle(msg: Any, tools: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """One JSON-RPC message in, one reply out (None for notifications)."""
    if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or not isinstance(msg.get("method"), str):
        mid = msg.get("id") if isinstance(msg, dict) else None
        return _error(mid, -32600, "Invalid Request")
    mid, method, params = msg.get("id"), msg["method"], msg.get("params") or {}
    if "id" not in msg:                    # notifications/initialized and friends
        return None

    if method == "initialize":
        want = params.get("protocolVersion")
        return _ok(mid, {
            "protocolVersion": want if want in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0],
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            "instructions": INSTRUCTIONS,
        })
    if method == "ping":
        return _ok(mid, {})
    if method == "tools/list":
        return _ok(mid, {"tools": [{k: v for k, v in t.items() if k != "fn"} for t in tools]})
    if method == "tools/call":
        name = params.get("name")
        tool = next((t for t in tools if t["name"] == name), None)
        if tool is None:
            return _error(mid, -32602, f"Unknown tool: {name}")
        args = params.get("arguments") or {}
        if not isinstance(args, dict):
            args = {}
        try:
            text, failed = str(tool["fn"](args)), False
        except Exception as e:  # noqa: BLE001 - one bad tool must not end the session
            from bookmind.mcp.tools import ToolError

            if not isinstance(e, ToolError):
                print(f"[mcp] {name}: {e!r}", file=sys.stderr)
                text = f"เครื่องมือขัดข้อง: {type(e).__name__}"
            else:
                text = str(e)
            failed = True
        return _ok(mid, {"content": [{"type": "text", "text": text}], "isError": failed})
    return _error(mid, -32601, f"Method not found: {method}")


def handle_http(body: Any, tools: List[Dict[str, Any]]) -> Optional[Any]:
    """A POST /mcp body: one message, or a batch (replies keep their order, notifications drop)."""
    if isinstance(body, list):
        if not body:
            return _error(None, -32600, "Invalid Request")
        replies = [r for r in (handle(m, tools) for m in body) if r is not None]
        return replies or None
    return handle(body, tools)


def serve(tools: List[Dict[str, Any]], stdin=None, stdout=None) -> int:
    stdin = stdin or sys.stdin
    stdout = stdout or sys.stdout
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            reply: Optional[Dict[str, Any]] = _error(None, -32700, "Parse error")
        else:
            reply = handle(msg, tools)
        if reply is not None:
            stdout.write(json.dumps(reply, ensure_ascii=False) + "\n")
            stdout.flush()
    return 0
