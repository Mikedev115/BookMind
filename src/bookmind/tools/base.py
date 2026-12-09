"""
Tool framework ของ agent loop

Tool = ชื่อ + คำอธิบาย + JSON Schema ของพารามิเตอร์ + run()
- ข้อความที่โมเดลอ่าน (description, guidance, output, error) เป็นอังกฤษล้วน; title ไว้โชว์ใน UI เป็นไทยได้
- run() ห้าม raise ออกมา — ถ้าพังให้คืน ToolResult(error=True) เพื่อให้โมเดลอ่านแล้วแก้เอง
- guidance() คือคำแนะนำที่ผูกกับ tool นั้น ส่งไปพร้อมผลลัพธ์ "ครั้งแรกที่ใช้" แทนที่จะอยู่ใน system prompt ทุกรอบ
  (ยกหลักการมาจาก Aetox: ทุกตัวอักษรใน prompt ถูกจ่ายซ้ำทุก request)
- ผลลัพธ์ที่เป็น "แหล่งอ้างอิง" ลงทะเบียนใน SourceRegistry เพื่อให้ได้เลข [n] ที่คงที่ตลอด run
"""
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from bookmind.providers.shared.types import ToolSpec

FALLBACK_OUTPUT_LIMIT = 8000


@dataclass
class ToolResult:
    output: str                 # ข้อความที่ส่งกลับให้โมเดลอ่าน (อังกฤษ)
    title: str = ""             # สรุปสั้น ๆ ไว้แสดงใน UI (ไทยได้)
    error: bool = False
    net_error: bool = False     # ล้มเหลวก่อนถึงเซิร์ฟเวอร์ (DNS/connect/timeout) — ใช้กับ guard "เว็บล่ม"
    metadata: Dict[str, Any] = field(default_factory=dict)


class SourceRegistry:
    """แหล่งอ้างอิงทั้งหมดที่ tool หาเจอ พร้อมเลข [n] ที่คงที่ตลอด run"""

    def __init__(self):
        self._items: List[Dict[str, Any]] = []
        self._index: Dict[str, int] = {}
        self._shown: set = set()   # เลข [n] ที่ข้อความเต็มอยู่ใน transcript ของโมเดลแล้ว
        self.version = 0  # เพิ่มทุกครั้งที่มีของใหม่ — loop ใช้ตัดสินว่าต้องส่ง event sources ไหม

    @staticmethod
    def _fingerprint(text: str) -> str:
        return " ".join(text[:200].lower().split())

    def add(self, text: str, score: float = 0.0, title: str = "ไม่ระบุ", url: Optional[str] = None,
            kind: str = "book", key: Optional[str] = None, extra: Optional[Dict[str, Any]] = None) -> int:
        key = key or url or self._fingerprint(text)
        if key in self._index:
            rank = self._index[key]
            if score > self._items[rank - 1]["score"]:
                self._items[rank - 1]["score"] = round(float(score), 3)
            return rank
        self._items.append({
            "rank": len(self._items) + 1,
            "title": title,
            "text": text,
            "score": round(float(score), 3),
            "url": url,
            "kind": kind,
            "extra": extra or {},
        })
        rank = len(self._items)
        self._index[key] = rank
        self.version += 1
        return rank

    @staticmethod
    def chunk_key(chunk_id: int) -> str:
        """คีย์ของ passage จากคลัง — ที่เดียวในระบบที่รู้ว่าผูกกับ SourceRegistry ด้วย "chunk:<id>"

        tool ส่งคีย์นี้ตอน add() และอ่าน [n] กลับด้วย rank_of_chunk() ดังนั้น mapping chunk_id -> [n]
        มีเจ้าของเดียว ไม่กระจายไปตาม tool ต่าง ๆ"""
        return f"chunk:{chunk_id}"

    def rank_of_chunk(self, chunk_id: int) -> Optional[int]:
        """[n] ที่โมเดลเห็นสำหรับ chunk_id นี้ (None = passage นี้ยังไม่เคยแสดงใน run นี้)"""
        return self._index.get(self.chunk_key(chunk_id))

    def first_show(self, rank: int) -> bool:
        """True ถ้า passage นี้ยังไม่เคยส่งข้อความเต็มให้โมเดลใน transcript (แล้วจดว่าส่งแล้ว)

        บทเรียนจาก Aetox (TOKEN-AUDIT): cache ประหยัดแค่เครือข่าย ไม่ประหยัด context — อ่านซ้ำแล้วไบต์เดิมก็ถูกจ่ายอีกรอบ
        ที่ต้องแก้คือที่ tool: ส่ง "ตัวชี้ไปที่ของที่เคยส่งแล้ว" แทนข้อความซ้ำ"""
        if rank in self._shown:
            return False
        self._shown.add(rank)
        return True

    def forget_shown(self) -> None:
        """ข้อความเก่าถูกตัดออกจาก transcript แล้ว (microcompact) — ตัวชี้ที่ว่า "เคยส่งแล้ว" ใช้ไม่ได้อีก"""
        self._shown.clear()

    def get(self, rank: int) -> Optional[Dict[str, Any]]:
        return self._items[rank - 1] if 1 <= rank <= len(self._items) else None

    def as_list(self, text_limit: int = 300) -> List[Dict[str, Any]]:
        """รูปแบบที่ส่งให้ UI (ไม่รวม extra ภายใน)"""
        return [
            {k: (v[:text_limit] if k == "text" else v) for k, v in s.items() if k != "extra"}
            for s in self._items
        ]

    def __len__(self) -> int:
        return len(self._items)


@dataclass
class ToolContext:
    """สิ่งที่ tool ใช้ร่วมกันใน run เดียว"""
    sources: SourceRegistry = field(default_factory=SourceRegistry)
    get_searcher: Optional[Callable[[], Any]] = None
    attachment_path: Optional[str] = None
    attachment_name: Optional[str] = None
    spiller: Any = None                      # core.agent.spill.Spiller | None
    cancel: Optional[threading.Event] = None


class Tool(ABC):
    name: str = ""
    description: str = ""
    # JSON Schema ของ arguments
    parameters: Dict[str, Any] = {"type": "object", "properties": {}}
    # tool ที่ "ดูอย่างเดียว" (ค้น/อ่าน) — กฎ repeat-wall ข้อ 2 ใช้กับกลุ่มนี้เท่านั้น
    look_only: bool = True
    # tool ที่พึ่งเครือข่ายภายนอก — กฎ "เว็บล่ม" ใช้กับกลุ่มนี้
    is_web: bool = False

    def spec(self) -> ToolSpec:
        return ToolSpec(name=self.name, description=self.description, parameters=self.parameters)

    def guidance(self, args: Dict[str, Any]) -> str:
        """คำแนะนำที่ไปกับ tool นี้ (อังกฤษ) — ส่งพร้อมผลลัพธ์ครั้งแรกเท่านั้น"""
        return ""

    def validate(self, args: Dict[str, Any]) -> Optional[str]:
        """ตรวจ arguments คร่าว ๆ ตาม schema — คืนข้อความ error (อังกฤษ) ถ้าผิด"""
        props = self.parameters.get("properties", {})
        for req in self.parameters.get("required", []):
            if req not in args or args[req] in (None, ""):
                return f"missing required parameter '{req}'"
        types = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "array": list}
        for key, val in args.items():
            spec = props.get(key)
            if not spec:
                continue
            want = types.get(spec.get("type"))
            if want and not isinstance(val, want):
                # โมเดลเล็กชอบส่ง "5" แทน 5
                if spec.get("type") == "integer" and isinstance(val, str) and val.strip().lstrip("-").isdigit():
                    args[key] = int(val)
                    continue
                if spec.get("type") == "array" and isinstance(val, str):
                    args[key] = [val]
                    continue
                return f"parameter '{key}' must be of type {spec.get('type')}"
        return None

    @abstractmethod
    def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        ...


def truncate_output(text: str, limit: int = FALLBACK_OUTPUT_LIMIT) -> str:
    """ตัดแบบหยาบ — ใช้เฉพาะเมื่อไม่มี Spiller (ปกติให้ Spiller เก็บผลเต็มไว้ให้อ่านต่อ)"""
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n\n[… output cut at {limit} characters …]"
