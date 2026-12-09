# Changelog

รูปแบบตาม [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) · เลขรุ่นตาม [SemVer](https://semver.org/)
เวอร์ชันปัจจุบันอยู่ใน `pyproject.toml` (`bookmind --version` อ่านค่านี้)

## [Unreleased]

## [6.0.0] — 2026-12-10

### Added

- CLI 8 คำสั่ง: `index` · `serve` · `ask` · `chat` · `books` · `mcp` · `doctor` · `eval`
  (`web_server.py` และ `build_index.py` เหลือเป็น shim ที่เตือนแล้วส่งต่อไปคำสั่งใหม่)
- MCP server สองทางจากโค้ดชุดเดียว: stdio (`bookmind mcp`) และ `POST /mcp` — หกเครื่องมือ
  (`search_books` · `read_book` · `list_books` · `book_outline` · `read_section` · `ask_bookmind`)
- `/v1` สำหรับเอเจนภายนอก: `search` · `books` · `outline` · `section` · `chunks/{id}` · `ask` · `/health`
- ชั้น `turn/` — executor + approval gate เดียวที่ทุก tool call ต้องผ่าน
- ฉบับ/ปี: `year` · `edition_status` · `family` · `valid_to` พร้อมนโยบายคืนฉบับปัจจุบันชุดเดียว
  (รายละเอียดใน `docs/editions.md`)
- เอกสาร `docs/architecture.md` · `docs/cli.md` · `docs/mcp.md` · `docs/editions.md`
  และ `docs/verify-v6.md` (หลักฐานว่าทุกเส้นทำงานจริงบนเครื่องผู้พัฒนา)
- `CONTRIBUTING.md` · `CODE_OF_CONDUCT.md` · `SECURITY.md` · `THIRD-PARTY-NOTICES.md`

### Changed

- ย้ายทั้งระบบเข้าแพ็กเกจ `src/bookmind/` (เดิมกระจายอยู่ที่ `core/`, `services/`, `api/`, `web/` ที่ root)
- ตัวเก็บเวกเตอร์เปลี่ยนจาก FAISS เป็น Qdrant (local mode ใต้ `storage/qdrant`; ตั้ง `QDRANT_URL` เพื่อใช้ server)
- หน้า Settings รวมศูนย์: ผู้ให้บริการ · Embedding · Reranker · การค้นหา · Agent · เครื่องมือ
  (`/providers` เดิมเปลี่ยนเป็น redirect ไป `/settings#providers`)
- agent loop เรียก tool ซ้ำได้ไม่จำกัดรอบ (ตั้งเพดานได้) พร้อม repeat-wall, spill และ prompt cache
- `README.md` และ `docs/technical_guide.md` เขียนใหม่ให้ตรงโค้ดที่รันอยู่ — หัวข้อดีไซน์เก่าติดป้าย "ของรุ่นก่อน"

### Removed

- `discord_bot.py` และ env `DISCORD_TOKEN`/`BOOKMIND_URL` ที่ไม่มีโค้ดอ่านแล้ว
- `faiss-cpu` ออกจาก `requirements.txt` และ `pyproject.toml`
- โฟลเดอร์ `core/`, `services/`, `api/`, `web/` ที่ root (ย้ายเข้า `src/bookmind/`)

## ก่อน 6.0.0

ประวัติก่อนหน้านี้อยู่ใน `git log` — โปรเจกต์เริ่มจาก RAG แบบค้นครั้งเดียว (HyDE → hybrid search →
rerank → Gemini) แล้วค่อยแทนที่ด้วย agent loop ในรุ่น 5.x
