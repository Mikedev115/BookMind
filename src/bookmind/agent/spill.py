"""
Spill-and-trim — ผลลัพธ์ tool ที่ใหญ่เกินจะเก็บเต็มลงไฟล์ แล้วส่งหัว+ท้ายพร้อม id ให้ไปอ่านต่อได้
(ยกจาก internal/turn/spill.go ของ Aetox)

ทำไมไม่ตัดทิ้งเฉย ๆ: ข้อความที่ตัดแล้วหายไปจากทุกที่ ทางเดียวที่โมเดลเหลือคือเรียก tool ใหม่แล้วหวังว่า
รอบนี้จะได้น้อยลง. เก็บ "ท้าย" ไว้ด้วยเพราะ tool มักสรุป/บอกวิธีอ่านต่อไว้ท้ายผลลัพธ์
"""
import os
import re
import time
from typing import Optional

SPILL_KEEP = 24  # เก็บไฟล์ล่าสุดกี่ไฟล์ต่อแชต


class Spiller:
    def __init__(self, directory: Optional[str], limit: int = 8000, head_ratio: float = 0.7):
        self.directory = directory
        self.limit = limit
        self.head = int(limit * head_ratio)
        self.tail = limit - self.head
        self._seq = 0

    def trim(self, tool_name: str, body: str) -> str:
        if self.limit <= 0 or len(body) <= self.limit:
            return body
        omitted = len(body) - self.head - self.tail
        ident = self._save(tool_name, body)
        marker = f"\n\n[… {omitted} characters omitted"
        if ident:
            marker += f" — full output saved as '{ident}'; call read_output with that id and an offset to read more"
        marker += " …]\n\n"
        return body[: self.head] + marker + body[-self.tail:]

    def _save(self, tool_name: str, body: str) -> Optional[str]:
        if not self.directory:
            return None
        try:
            os.makedirs(self.directory, exist_ok=True)
            self._seq += 1
            safe = re.sub(r"[^a-z0-9_]+", "", tool_name.lower()) or "tool"
            ident = f"{int(time.time())}-{self._seq}-{safe}"
            with open(os.path.join(self.directory, ident + ".txt"), "w", encoding="utf-8") as f:
                f.write(body)
            self._prune()
            return ident
        except OSError:
            return None

    def _prune(self):
        try:
            files = sorted(
                (os.path.join(self.directory, n) for n in os.listdir(self.directory) if n.endswith(".txt")),
                key=os.path.getmtime,
            )
            for old in files[:-SPILL_KEEP]:
                os.remove(old)
        except OSError:
            pass

    def read(self, ident: str, offset: int = 0, length: int = 6000) -> Optional[str]:
        """อ่านผลที่เคย spill (ident ต้องเป็นรูปแบบที่เราสร้างเท่านั้น กัน path traversal)"""
        if not self.directory or not re.fullmatch(r"\d+-\d+-[a-z0-9_]+", ident or ""):
            return None
        path = os.path.join(self.directory, ident + ".txt")
        try:
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()
        except OSError:
            return None
        return text[offset: offset + length] if offset < len(text) else ""
