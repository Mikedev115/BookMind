"""
Tools: read_attachment (ไฟล์แนบของผู้ใช้) และ read_output (อ่านผลลัพธ์ tool ที่ถูก spill ลงไฟล์)
"""
import os
from typing import Any, Dict

from bookmind.tools.base import Tool, ToolContext, ToolResult

PAGE_CHARS = 6000


class ReadAttachmentTool(Tool):
    name = "read_attachment"
    description = (
        "Read the file the user attached to this chat. Long files come back in windows: pass `offset` to continue."
    )
    parameters = {
        "type": "object",
        "properties": {
            "offset": {"type": "integer", "description": "Character offset to start from (default 0)"},
        },
    }

    def __init__(self):
        self._cache: Dict[str, str] = {}

    def _load(self, path: str) -> str:
        if path not in self._cache:
            from bookmind.ingest.loader import DocumentLoader
            docs = DocumentLoader.load(path)
            self._cache[path] = "\n".join(d["content"] for d in docs) if docs else ""
        return self._cache[path]

    def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        path = ctx.attachment_path
        if not path or not os.path.isfile(path):
            return ToolResult("There is no attached file in this chat.", title="ไม่มีไฟล์แนบ", error=True)
        try:
            text = self._load(path)
        except Exception as e:
            return ToolResult(f"The attached file could not be read: {e}", title="อ่านไฟล์แนบไม่สำเร็จ", error=True)
        if not text.strip():
            return ToolResult("The attached file has no readable text.", title="ไฟล์ว่าง", error=True)

        offset = max(0, int(args.get("offset") or 0))
        name = ctx.attachment_name or os.path.basename(path)
        part = text[offset: offset + PAGE_CHARS]
        if not part:
            return ToolResult(f"offset {offset} is past the end of the file ({len(text)} characters).",
                              title="เกินความยาวไฟล์", error=True)
        rank = ctx.sources.add(part, score=1.0, title=f"ไฟล์แนบ: {name}", kind="attachment",
                               key=f"attachment:{name}:{offset}")
        tail = ""
        if offset + PAGE_CHARS < len(text):
            tail = f"\n\n[More follows — call read_attachment again with offset={offset + PAGE_CHARS}]"
        return ToolResult(
            f"[{rank}] {name} (characters {offset}-{offset + len(part)} of {len(text)})\n{part}{tail}",
            title=f"อ่านไฟล์แนบ {name}",
        )


class ReadOutputTool(Tool):
    name = "read_output"
    description = (
        "Read more of a tool result that was too long and was saved to a file. "
        "Pass the saved id from the note at the end of that result, and an offset."
    )
    parameters = {
        "type": "object",
        "properties": {
            "id": {"type": "string", "description": "The saved id named in the omission note"},
            "offset": {"type": "integer", "description": "Character offset to start from (default 0)"},
        },
        "required": ["id"],
    }

    def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        spiller = ctx.spiller
        offset = max(0, int(args.get("offset") or 0))
        text = spiller.read(args["id"], offset) if spiller else None
        if text is None:
            return ToolResult(f"No saved output with id '{args['id']}'.", title="ไม่พบผลลัพธ์ที่บันทึก", error=True)
        if text == "":
            return ToolResult(f"offset {offset} is past the end of the saved output.", title="เกินความยาว", error=True)
        more = len(text) == 6000
        tail = f"\n\n[More follows — call read_output again with offset={offset + len(text)}]" if more else ""
        return ToolResult(text + tail, title="อ่านผลลัพธ์ที่บันทึกไว้")
