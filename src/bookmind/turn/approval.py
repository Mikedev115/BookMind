"""
การอนุมัติ tool call — จุดเดียวที่ทุก call ต้องผ่านก่อนถึง tool จริง (แนวเดียวกับ Aetox internal/turn)

นโยบายตอนนี้:
  • tool ที่ "ดูอย่างเดียว" (look_only True) → อนุญาต
  • ชื่อที่ไม่อยู่ใน registry → ปฏิเสธ (บทเรียน Aetox: ชื่อที่ไม่รู้จักต้องไม่ตกผ่านไปด้วยเหตุผลว่า "คงไม่มีพิษภัย")
  • tool ที่เขียนได้ (look_only False) → ปฏิเสธ เพราะยังไม่มี tool แบบนั้นในระบบ และไม่มีใครนั่งอนุมัติอยู่

ตัดสินจากชื่อกับ look_only ของ tool เท่านั้น — ไม่อ่าน arguments เลย (ไม่มี heuristics บน args)
"""
from dataclasses import dataclass
from typing import Any, Dict

from bookmind.tools.registry import CATALOG


@dataclass(frozen=True)
class Decision:
    """ผลการอนุมัติ — reason (อังกฤษ) คือข้อความที่โมเดลจะอ่านเมื่อถูกปฏิเสธ"""
    allowed: bool
    reason: str = ""


def resolve_approval(name: str, args: Dict[str, Any]) -> Decision:
    """ตัดสินว่า tool call นี้รันได้หรือไม่ — ฟังก์ชันเดียว ไม่มี branching ตาม args

    รับ args ไว้ให้ signature ครบ (ชั้นนี้ยังไม่ใช้) — ถ้าวันหนึ่งมีนโยบายที่ต้องดู args ให้เพิ่มที่นี่
    ที่เดียว ไม่กระจายไปตาม tool
    """
    tool_cls = CATALOG.get(name)
    if tool_cls is None:
        known = ", ".join(sorted(CATALOG)) or "(none)"
        return Decision(False, f"There is no tool named '{name}'. This call was not run. Available tools: {known}.")
    if not tool_cls.look_only:
        return Decision(False, f"'{name}' can change data and nothing in this turn may approve that. It was not run.")
    return Decision(True)
