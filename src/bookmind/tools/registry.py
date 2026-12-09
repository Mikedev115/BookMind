"""
Tool registry — ชุด tool ของแต่ละคำถาม, กลุ่ม, เวลาที่ให้ต่อ tool, และ spec ที่ส่งให้โมเดล

แยกออกจาก loop โดยตั้งใจ: loop ไม่รู้ชื่อ tool ตัวใดเป็นพิเศษ มันได้ list ของ Tool แล้วเรียกผ่าน
interface เดียว (spec/validate/run) ส่วน "ชุดไหนเปิด" "ตัวไหนอยู่กลุ่มไหน" "ตัวไหนให้กี่วินาที"
เป็นนโยบายที่อยู่ที่นี่ — และ turn/approval อ่านชื่อ/look_only จาก CATALOG โดยไม่ต้องมีชุด tool ของคำถาม
"""
from typing import Dict, Iterable, List, Optional, Tuple, Type

from bookmind.providers.shared.types import ToolSpec
from bookmind.tools.attachment import ReadAttachmentTool, ReadOutputTool
from bookmind.tools.base import Tool
from bookmind.tools.books import (BookOutlineTool, ListBooksTool, ReadBookTool, ReadSectionTool,
                                  SearchBooksTool)
from bookmind.tools.web import WebFetchTool, WebSearchTool

# เวลาที่ให้ tool หนึ่ง call (วินาที) — ค่าที่ไม่รู้จักใช้ AgentConfig.tool_timeout (60)
DEFAULT_TIMEOUT = 60.0
TIMEOUTS: Dict[str, float] = {
    "search_books": 90.0,   # embedding + BM25 + rerank บน CPU: 60 วินาทีไม่พอเมื่อคลังใหญ่
}

# กลุ่ม tool — ใช้เปิด/ปิดเป็นชุด (web ตามการตั้งค่า, attachment ตามไฟล์แนบ) และใช้ตอบว่า tool นี้ทำอะไร
GROUPS: Dict[str, Tuple[str, ...]] = {
    "books": ("search_books", "read_book", "list_books", "book_outline", "read_section"),
    "web": ("web_search", "web_fetch"),
    "attachment": ("read_attachment", "read_output"),
}

# ทุก tool ที่ระบบรู้จัก (ชื่อ -> class): ที่เดียวที่ตอบว่า "ชื่อนี้เป็น tool จริงไหม"
# approval อ่าน look_only/is_web จาก class attribute — tool ทุกตัวประกาศสองค่านี้ไว้ที่ class จึงไม่ต้อง instantiate
CATALOG: Dict[str, Type[Tool]] = {
    cls.name: cls for cls in (SearchBooksTool, ReadBookTool, ListBooksTool, BookOutlineTool, ReadSectionTool,
                              ReadOutputTool, ReadAttachmentTool, WebSearchTool, WebFetchTool)
}

# ชื่อที่คนอ่าน + คำอธิบายสั้น สำหรับหน้า Settings (ที่เดียวที่รู้ว่า tool ตัวนี้ทำอะไร)
GROUP_INFO: Dict[str, str] = {"books": "คลังหนังสือ", "web": "อินเทอร์เน็ต", "attachment": "ไฟล์แนบ"}
INFO: Dict[str, Tuple[str, str]] = {
    "search_books": ("ค้นในหนังสือ", "ค้นเนื้อหาทุกเล่มตามคำถาม แล้วคืนช่วงข้อความที่ตรง"),
    "read_book": ("อ่านหนังสือ", "อ่านเนื้อหาช่วงที่ระบุในเล่ม"),
    "list_books": ("รายชื่อหนังสือ", "ดูรายชื่อหนังสือทั้งหมดในคลัง"),
    "book_outline": ("สารบัญ", "ดูโครงเรื่องและหัวข้อของเล่ม"),
    "read_section": ("อ่านตามหัวข้อ", "อ่านเนื้อหาตามบทหรือหัวข้อที่ระบุ"),
    "read_attachment": ("อ่านไฟล์แนบ", "อ่านไฟล์ที่แนบมากับข้อความ"),
    "read_output": ("อ่านผลลัพธ์ยาว", "อ่านผลที่ถูกตัดตอนจากเครื่องมือตัวอื่น"),
    "web_search": ("ค้นเว็บ", "ค้นหาข้อมูลบนอินเทอร์เน็ต"),
    "web_fetch": ("เปิดหน้าเว็บ", "เปิด URL แล้วอ่านเนื้อหา"),
}


def disabled_tools() -> set:
    """ชื่อ tool ที่ปิดไว้ใน Settings — อ่านทุกครั้ง คำถามถัดไปจึงเห็นค่าที่เพิ่งบันทึก"""
    import json

    from bookmind.platform.db import db
    raw = db.get_setting("tools_disabled") or ""
    if not raw:
        return set()
    try:
        names = json.loads(raw)
    except (TypeError, ValueError):
        names = str(raw).split(",")
    if not isinstance(names, list):
        names = [names]
    return {str(n).strip() for n in names if str(n).strip() in CATALOG}


def build_tools(use_web_search: bool = False, has_attachment: bool = False) -> List[Tool]:
    """ชุด tool ของคำถามหนึ่ง — instance ใหม่ทุกครั้ง (state ระดับโปรเซสอยู่ใน module ของ tool เอง)

    tool ที่ปิดในหน้า Settings จะไม่ถูกสร้างเลย: มันไม่ขึ้นใน spec ที่ส่งให้โมเดลและไม่มีโทเคนของมัน
    """
    tools: List[Tool] = [SearchBooksTool(), ReadBookTool(), ListBooksTool(),
                         BookOutlineTool(), ReadSectionTool(), ReadOutputTool()]
    if has_attachment:
        tools.append(ReadAttachmentTool())
    if use_web_search:
        tools += [WebSearchTool(), WebFetchTool()]
    off = disabled_tools()
    return [t for t in tools if t.name not in off]


def specs(tools: Iterable[Tool]) -> List[ToolSpec]:
    """spec (JSON Schema) ที่ส่งให้ provider — ที่เดียวที่แปลง list ของ Tool เป็น schema"""
    return [t.spec() for t in tools]


def group_of(name: str) -> Optional[str]:
    """กลุ่มของ tool นี้ (None = ชื่อที่ไม่อยู่ใน registry)"""
    for group, names in GROUPS.items():
        if name in names:
            return group
    return None


def timeout_for(name: str, default: float = DEFAULT_TIMEOUT) -> float:
    """เวลาที่ให้ tool นี้ต่อหนึ่ง call"""
    return TIMEOUTS.get(name, default)
