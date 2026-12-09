# การมีส่วนร่วมพัฒนา BookMind

ขอบคุณที่สนใจครับ — issue คำถาม หรือ PR ล้วนมีประโยชน์
โปรเจกต์นี้คือระบบถามตอบจากหนังสือและเอกสารของคุณเอง (RAG แบบ agent ที่เรียก tool เอง)
แผนที่ชั้นและสัญญาระหว่างชั้นอยู่ที่ [docs/architecture.md](docs/architecture.md) — อ่านก่อนแก้ส่วนไหนก็ตาม

## สิ่งที่อยากได้

- บั๊กที่ทำซ้ำได้: บอกคำสั่ง/ข้อมูลที่ทำให้เกิด และสิ่งที่เห็นกับสิ่งที่ควรเป็น
- เอกสารที่ไม่ตรงกับโค้ด — โปรเจกต์นี้นับเป็นบั๊ก ไม่ใช่ของแถม
- parser/OCR adapter ใหม่, provider ใหม่, tool ใหม่ — ทำตามสัญญาใน `architecture.md`
- คำแปล README และ docs

## ตั้งเครื่อง

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install -e .
cp .env.example .env
.venv/bin/python -m pytest tests -q      # 371 ข้อ — ไม่โหลดโมเดล ไม่ต้องมี Qdrant server
```

Qdrant ใช้ local mode ใต้ `storage/qdrant` — ไม่ต้องเปิด container หรือติดตั้ง server
คำสั่งทั้งหมดอยู่ใน [docs/cli.md](docs/cli.md)

## กติกาโค้ด

- ชั้นห้าม import ข้ามกันตาม [docs/architecture.md](docs/architecture.md): `rag` ห้าม import `providers`/`agent`,
  `providers` ห้าม import `rag`/`agent` — agent เชื่อมสองฝั่งผ่าน tool เท่านั้น
- ทุก tool call ผ่าน `src/bookmind/turn/approval.py` — route ห้ามเรียก tool ตรง
- tool ใหม่: สร้างใน `src/bookmind/tools/` แล้วลงทะเบียนใน `build_tools()` — ไม่ต้องแก้ loop
- ข้อความที่โมเดลอ่าน (system prompt, tool description, error ของ tool) เป็นอังกฤษ;
  ข้อความถึงผู้ใช้เป็นไทย
- comment อธิบายเหตุผลหรือกับดักที่โค้ดบอกไม่ได้ ไม่เล่าการเปลี่ยนแปลง
- หนึ่ง statement ต่อบรรทัด ตามที่ formatter ของภาษาจัดไว้

## คอมมิต

รูปแบบเดียวกับประวัติใน repo — ตัวพิมพ์เล็ก `type(scope): สรุปสั้น`

```
feat(rag): …
fix(providers): …
docs: …
test: …
chore: …
```

หนึ่งคอมมิต = หนึ่งเรื่อง และรัน `.venv/bin/python -m pytest tests -q` ผ่านก่อน
body อธิบายว่าอะไรเสีย ทำไมเกิด และอะไรตั้งใจไม่ทำ

## PR

- อธิบายว่าอะไรเสีย/อะไรขาด และทำไมวิธีนี้
- มีเทสต์ที่พิสูจน์พฤติกรรมใหม่ (หรือบอกให้ชัดว่าทำไมไม่มี)
- อัปเดต `docs/` เมื่อพฤติกรรมเปลี่ยน — หัวข้อที่เป็นประวัติต้องติดป้าย "ของรุ่นก่อน" เสมอ
  (ดูหัว `docs/technical_guide.md` เป็นตัวอย่าง)
