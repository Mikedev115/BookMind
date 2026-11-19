"""
Repeat wall — กันโมเดลเดินชนกำแพงเดิมซ้ำ ๆ (ยกหลักการมาจาก internal/turn/repeat_wall.go ของ Aetox)

โมเดลเล็กวนได้หลายแบบ และ guard แต่ละข้อแคบโดยตั้งใจ — ทุกข้อไม่แตะการทำงานปกติ:

  1. call เดิมเป๊ะ + ล้มเหลวแบบเดิมเป๊ะ: ครั้งที่ 2 ยังรัน (เครือข่ายอาจหลุดแค่ครั้งเดียว)
     ครั้งที่ 3 ไม่รัน. call อื่นคั่นเมื่อไรก็เริ่มนับใหม่ — แก้แล้วลองใหม่ไม่ถูกแตะ
  2. tool แบบ "ดูอย่างเดียว" (ค้น/อ่าน) ตอบ call เดิมด้วยผลเดิม 3 ครั้งภายใน 8 call ล่าสุด
     การดูซ้ำสิ่งที่ไม่เปลี่ยนไม่มีทางได้คำตอบใหม่ → แนบข้อความหยุด
  3. ค้น/อ่านเยอะเกินโดยไม่ตอบสักที: ไม่บล็อก แค่ "บอก" 2 ครั้งที่เส้นที่กำหนด
  4. เว็บล่มระดับต่ำกว่า HTTP (DNS/connect/timeout) ติดกัน N ครั้ง: เลิกเรียก web tool ทั้ง turn
     (Aetox วัดจริง: 787 call ล้มเหลวด้วยสาเหตุเดียวกัน เพราะแต่ละ call ใช้ URL ใหม่ กฎ 1 จึงไม่ทำงาน)

ข้อความที่คืนให้โมเดลเป็นอังกฤษล้วน — โมเดลคือคนอ่าน ไม่ใช่ผู้ใช้
"""
import hashlib
import json
from collections import deque
from typing import Any, Deque, Dict, Optional, Tuple

REPEAT_FAIL_LIMIT = 2      # รันซ้ำได้อีกครั้งเดียวหลังล้มเหลวแบบเดิม
LOOK_WINDOW = 8
LOOK_REPEAT_LIMIT = 3
SWEEP_NOTE_AFTER = 8       # จำนวน call ทั้ง turn ที่เริ่มเตือนครั้งแรก
SWEEP_NOTE_AGAIN = 16
NET_DOWN_AFTER = 3

REPEAT_FAIL_MESSAGE = (
    "Not run: this exact call has already failed the same way {n} times in a row. "
    "Do not repeat it. Change the arguments, use a different tool, or answer with what you already have."
)
LOOK_REPEAT_NOTE = (
    "\n\n[Note: you have now looked at this same thing {n} times and it returned the same result each time. "
    "Looking again cannot change the answer. Use what you have, search for something different, or answer.]"
)
SWEEP_NOTE = (
    "\n\n[Note: {n} tool calls so far this turn. If you already have enough to answer, stop searching and answer now; "
    "only keep going for a specific fact that is still missing.]"
)
NET_DOWN_MESSAGE = (
    "Not run: the network looks unreachable (the last {n} web calls failed before reaching any server). "
    "Web tools are off for the rest of this turn. Answer from what you already have and tell the user the web was unavailable."
)


def call_key(name: str, args: Dict[str, Any]) -> str:
    return f"{name}:{json.dumps(args, sort_keys=True, ensure_ascii=False, default=str)}"


def _digest(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8", "ignore")).hexdigest()


class RepeatWall:
    """สถานะของ guard หนึ่งชุดต่อหนึ่ง turn"""

    def __init__(self):
        self._last_key: Optional[str] = None
        self._last_fail: Optional[str] = None
        self._fail_run = 0
        self._looks: Deque[Tuple[str, str]] = deque(maxlen=LOOK_WINDOW)
        self._calls = 0
        self._net_fail_run = 0
        self.net_down = False
        self.hits = 0  # จำนวนครั้งที่ guard ลงมือ (loop ใช้ตัดสินว่าควรบังคับสรุปไหม)

    # ── ก่อนรัน ──
    def check(self, name: str, args: Dict[str, Any], is_web: bool) -> Optional[str]:
        """คืนข้อความปฏิเสธถ้าไม่ควรรัน call นี้"""
        if is_web and self.net_down:
            self.hits += 1
            return NET_DOWN_MESSAGE.format(n=NET_DOWN_AFTER)
        if call_key(name, args) == self._last_key and self._fail_run >= REPEAT_FAIL_LIMIT:
            self.hits += 1
            return REPEAT_FAIL_MESSAGE.format(n=self._fail_run)
        return None

    # ── หลังรัน ──
    def record(self, name: str, args: Dict[str, Any], output: str, error: bool, look_only: bool,
               is_web: bool = False, net_error: bool = False) -> str:
        """บันทึกผล คืน output (อาจมีข้อความเตือนต่อท้าย)"""
        key = call_key(name, args)
        self._calls += 1

        # กฎ 1: ล้มเหลวซ้ำแบบเดิม
        if error:
            fail_sig = _digest(output)
            if key == self._last_key and fail_sig == self._last_fail:
                self._fail_run += 1
            else:
                self._fail_run = 1
            self._last_fail = fail_sig
        else:
            self._fail_run = 0
            self._last_fail = None
        self._last_key = key

        # กฎ 4: เว็บล่ม
        if is_web:
            if net_error:
                self._net_fail_run += 1
                if self._net_fail_run >= NET_DOWN_AFTER:
                    self.net_down = True
            else:
                self._net_fail_run = 0

        # กฎ 2: ดูซ้ำได้ผลเดิม
        if look_only and not error:
            self._looks.append((key, _digest(output)))
            same = sum(1 for k in self._looks if k == self._looks[-1])
            if same >= LOOK_REPEAT_LIMIT:
                self.hits += 1
                output += LOOK_REPEAT_NOTE.format(n=same)

        # กฎ 3: ค้นเยอะเกิน (บอกเฉย ๆ)
        if self._calls in (SWEEP_NOTE_AFTER, SWEEP_NOTE_AGAIN):
            output += SWEEP_NOTE.format(n=self._calls)
        return output
