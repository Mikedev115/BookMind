# 📚 BookMind

ระบบถามตอบจากหนังสือและเอกสารของคุณ ด้วย **agent ที่วนเรียกเครื่องมือเอง** (ค้นคลัง · อ่านบริบท · ค้นเว็บ · อ่านหน้าเว็บ · อ่านไฟล์แนบ)
แทนที่จะค้นครั้งเดียวแล้วตอบ โมเดลจะค้น → อ่านผล → ค้นด้วยคำอื่น → ... จนมั่นใจ แล้วจึงตอบพร้อมเลขอ้างอิง `[n]`

**Developed by [Aetox.dev](https://aetox.dev)** · License: MIT

📘 [สถาปัตยกรรม](docs/architecture.md) · 📘 [คำสั่ง CLI](docs/cli.md) · 📘 [MCP / HTTP สำหรับเอเจนอื่น](docs/mcp.md) · 📘 [วิธีทำงานของ agent](docs/agent_loop.md)

**v6 (ธ.ค. 2026):** รื้อโครงเป็นแพ็กเกจ `src/bookmind/` · เวกเตอร์ย้ายไป **Qdrant** · มี **CLI** และ **MCP** ให้เอเจนภายนอกใช้คลังได้โดยไม่ต้องผ่านเอเจนของ BookMind

---

## สถาปัตยกรรม

```mermaid
graph TD
    API[FastAPI /api] -->|SSE| WEB[Web UI]
    EXT[เอเจนภายนอก] -->|HTTP| V1["/v1: search·books·chunks·ask"]
    EXT -->|JSON-RPC| MCP[POST /mcp · bookmind mcp stdio]
    CLI[bookmind ask/books/index] -->|HTTP หรือ --local| API
    V1 --> TURN[turn/executor · approval]
    MCP --> V1
    API --> TURN
    TURN --> LOOP[agent loop]
    LOOP <--> LLM[providers]
    LOOP --> TOOLS[search_books / read_book / web_search / …]
    TOOLS --> RAG[rag: Searcher contract]
    RAG --> QD[(Qdrant)]
    RAG --> BM[BM25]
```

- **ตัวถือ index มีตัวเดียว** คือ `bookmind serve` — CLI/MCP/เว็บ/เอเจนอื่นเป็น client (`docs/architecture.md`)
- **ชั้น LLM กับชั้น RAG แยกกันเด็ดขาด** (ไม่ import กัน) agent เชื่อมสองฝั่งผ่าน tool เท่านั้น
- **ทุก tool call ผ่าน approval gate เดียว** (`src/bookmind/turn/approval.py`)

### ช่องที่เปลี่ยนได้โดยไม่ต้องแก้โค้ด

| ช่อง | ตั้งที่ | ค่าเริ่มต้น |
|---|---|---|
| **LLM** (ตัวตอบ) | Settings → ผู้ให้บริการ | llama.cpp, Ollama, LM Studio (local) หรือค่ายภายนอกที่เพิ่มเอง |
| **Embedding** | Settings → Embedding หรือ `EMBEDDING_MODEL` | `Qwen/Qwen3-Embedding-0.6B` |
| **Reranker** | `RERANKER_MODEL` | `Qwen/Qwen3-Reranker-0.6B` |
| **Keyword** | `keyword_retriever`, `keyword_tokenizer` | BM25 + `auto` |
| **Vector store** | `QDRANT_URL` (ไม่ตั้ง = local mode ใต้ `storage/qdrant`) | Qdrant local |
| **ตัวอ่าน PDF / OCR** | `PDF_PARSER`, `OCR_ENGINE`, `DOCLING_FORMATS` | `pymupdf`, `none` · docling อ่าน .docx/.pptx/.xlsx/.html/.epub แบบมีโครงสร้าง (หัวข้อ/ตาราง) เมื่อ `DOCLING_FORMATS` เปิด (ค่าเริ่มต้น) |

เปลี่ยน embedding แล้วต้อง `bookmind index --force` (ระบบตรวจและบอกชัด ไม่พังเงียบ)
ผลการอ่านไฟล์ถูก cache ที่ `storage/parse_cache/` — rebuild จึงไม่ต้อง parse PDF ใหม่

---

## เริ่มใช้งาน

```bash
python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install -e .
cp .env.example .env
```

**1. สร้าง index** (อ่านทุกไฟล์ใน `data/uploads/`, ลงทะเบียนในหน้า `/admin` ด้วย)

```bash
bookmind index            # หรือ --force เพื่อสร้างใหม่, --source DIR เพื่ออ่านจากที่อื่น
```

**2. เปิด service** (เว็บ + `/v1` + `POST /mcp`)

```bash
bookmind serve            # http://127.0.0.1:8081
./run_all.sh              # ทางเดียวกัน ผ่าน venv ในโปรเจกต์
```

**3. ถาม**

```bash
bookmind ask "เรือยาวเท่าไร"
bookmind books list
bookmind mcp --url http://127.0.0.1:8081     # ให้ Claude Code / เอเจนอื่นใช้คลังนี้
```

ตัวตอบค่าเริ่มต้นคือ llama.cpp (`llama-server`) — ต้องเปิดด้วย `--jinja` เพื่อให้เรียก tool ได้:

```bash
llama-server -m ~/models/<qwen-ขนาดเล็ก>.gguf --jinja -c 16384 --port 8080
```

พอร์ต 8080 เป็นของ llama-server ส่วน BookMind อยู่ที่ 8081 (`bookmind serve --port`)
ใช้ผู้ให้บริการอื่น: เปิด Settings → ผู้ให้บริการ → เพิ่มปลายทาง (Base URL + รูปแบบ API + คีย์) แล้วเลือกโมเดลที่ Settings → ตัวตอบ (LLM)
ไม่มีผู้ให้บริการเลย: `bookmind ask` บอกตรง ๆ ว่า `ผู้ให้บริการ LLM ใช้งานไม่ได้` และ exit 4 — คำสั่งดูคลัง (`books`, `/v1/search`) ยังใช้ได้

---

## เครื่องมือของ agent

| tool | ทำอะไร |
|---|---|
| `search_books` | ค้นคลัง (keyword + semantic + rerank) คืน passage พร้อม `chunk_id` และเลข `[n]` |
| `read_book` | อ่าน passage รอบ ๆ `chunk_id` (หรือ `[n]` เดิม) |
| `list_books` | รายชื่อเอกสารในคลัง |
| `book_outline` | สารบัญของเล่ม: ชื่อบท · หน้า · section id |
| `read_section` | อ่านทีละตอนตาม section id |
| `web_search` / `web_fetch` | ค้นเว็บ / อ่านหน้าเว็บ (เปิดด้วยปุ่มเว็บ) |
| `read_attachment` / `read_output` | ไฟล์แนบในแชต / ผล tool ที่ยาวเกินจนถูกบันทึกลงไฟล์ |

Loop ไม่จำกัดรอบ (ตั้งเพดานได้ใน Settings → Agent) และมีกลไกกันวนซ้ำ/เว็บล่ม/ผลลัพธ์ล้น — [docs/agent_loop.md](docs/agent_loop.md)

---

## โครงสร้างโปรเจกต์

```
pyproject.toml            entry point `bookmind` + dependencies
src/bookmind/
  cli/                    คำสั่ง (index · serve · ask · chat · books · mcp · doctor · eval)
  api/                    FastAPI: /api (เว็บเดิม) · /v1 (ภายนอก) · POST /mcp
  mcp/                    JSON-RPC 2.0 adapter (stdio + HTTP)
  turn/                   executor · approval gate · phases
  agent/                  loop · guards · prompts · spill · sources
  tools/                  registry + tool definitions
  rag/                    Searcher contract · Qdrant store · BM25 · rerank · metadata
  ingest/                 parser/OCR/parse cache
  providers/              LLM clients + provider catalog
  platform/               paths (BOOKMIND_HOME) · SQLite · library
  web/                    หน้าเว็บ (แชต, settings, admin, providers) + static
tests/                    pytest — ไม่โหลดโมเดล ไม่ต้องมี Qdrant server
scripts/                  ชุดวัดผลและสคริปต์ดูแล (เรียกผ่าน `bookmind eval`)
docs/                     architecture · cli · mcp · agent_loop · technical_guide
data/ storage/            ข้อมูลผู้ใช้ (ไม่เข้า git)
```

## เอกสารหลายฉบับ/ปี

คลังเดียวมีคู่มือเรื่องเดียวกันหลายปีได้ · BookMind ติด `year`/`edition_status`/`family` ให้แต่ละเล่ม ตอนอัปโหลดใส่ปีได้
(ฟอร์ม `year`, พ.ศ. หรือ ค.ศ. ก็ได้ — ไม่ใส่ระบบอ่านจากชื่อไฟล์) และค่าเริ่มค้นจะคืน **ฉบับปัจจุบันชุดเดียว**
ขอฉบับเก่าได้ด้วย `year=` หรือ `include_superseded` ทั้งใน tool, `/v1/search` และ MCP · ฉบับที่หมดอายุถูกกันออกพร้อมบอก
รายละเอียดและสัญญาทั้งหมด: [docs/editions.md](docs/editions.md)

## ทดสอบ

```bash
.venv/bin/python -m pytest tests -q          # 393 ข้อ (ไม่มีโมเดล/เครือข่ายจริง · 1 ข้อถูกข้ามเมื่อมี index)
bookmind eval retrieval                      # วัดคุณภาพ retrieval ด้วย eval/golden.jsonl (ต้องมี index)
```

## เพิ่มผู้ให้บริการ LLM / โมเดลใหม่

- **ผู้ให้บริการใหม่**: Settings → ผู้ให้บริการ → เพิ่มปลายทาง (ไม่ต้องแก้โค้ด) หรือเพิ่ม 1 รายการใน `PRESETS` ของ `src/bookmind/providers/registry.py`
- **Embedding/Reranker ใหม่**: เปลี่ยนชื่อโมเดล หรือเขียน adapter แล้วลงทะเบียนใน `src/bookmind/rag/registry.py` (แล้ว `bookmind index --force`)

## อื่น ๆ

- Windows + Ollama ใน WSL: [docs/DEVELOPER_OLLAMA_FIX.md](docs/DEVELOPER_OLLAMA_FIX.md)
- ชุดคำถามทดสอบระบบ: [docs/ชุดคำถามจำลองเพื่อทดสอบระบบ.md](docs/ชุดคำถามจำลองเพื่อทดสอบระบบ.md)

## การมีส่วนร่วม · ความปลอดภัย · สัญญาอนุญาต

- [CONTRIBUTING.md](CONTRIBUTING.md) — ตั้งเครื่อง รันเทสต์ กติกาโค้ดและคอมมิต
- [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) — กติกาชุมชน (Contributor Covenant 2.1)
- [SECURITY.md](SECURITY.md) — แจ้งช่องโหว่แบบส่วนตัว
- [CHANGELOG.md](CHANGELOG.md) — สิ่งที่เปลี่ยนในแต่ละรุ่น
- [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md) — ไลเซนส์ของ dependency (PyMuPDF เป็น AGPL — อ่านก่อนแจกไบนารี)
