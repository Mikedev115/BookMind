# BookMind — สถาปัตยกรรม v6

เอกสารนี้ตอบคำถามเดียว: **อะไรเป็นเจ้าของอะไร** และแต่ละชั้นคุยกันด้วยสัญญาอะไร
ถ้าจะแก้โค้ด ให้แก้ในชั้นที่เป็นเจ้าของเรื่องนั้น และคุยผ่านสัญญาที่เขียนไว้ที่นี่

## หลักเดียว: ตัวถือ index มีตัวเดียว

`bookmind serve` เป็นโปรเซสเดียวที่เปิด Qdrant store (local mode ล็อกโฟลเดอร์คนเดียว — qdrant-client issue #765)
CLI, MCP, เว็บ และเอเจนภายนอกเป็น **client** ทั้งหมด · `--local` คือทางเดียวที่โหลด index ในโปรเซสของตัวเอง
และใช้ได้เฉพาะเมื่อไม่มี service ถืออยู่

```
                        ┌──────────────── bookmind serve ────────────────┐
  เว็บ (web/) ──SSE──►  │ /api/*  (route เดิม)                            │
  เอเจนอื่น ──HTTP──►  │ /v1/*   (search · books · chunks · ask)         │──► QdrantStore ──► storage/qdrant
  เอเจนอื่น ──JSON-RPC►│ POST /mcp  (tools: search_books … ask_bookmind) │
                        │            │                                    │
                        │            ▼                                    │
                        │  turn/executor ──► agent/loop ──► tools/*       │
                        └─────────────────────────────────────────────────┘
  CLI (`bookmind ask|books|index`) ──HTTP──► /v1          (หรือ --local เมื่อไม่มี service)
  MCP client ──stdio──► `bookmind mcp` ──HTTP──► /v1      (หรือ --local)
```

## ชั้นและสัญญา

| ชั้น | ที่อยู่ | รับผิดชอบ | ห้าม |
|---|---|---|---|
| providers | `src/bookmind/providers/` | Provider interface + client + `PRESETS` | import `rag` หรือ `agent` |
| rag | `src/bookmind/rag/` | `contract.Searcher`, Qdrant store, BM25, rerank, index meta | import `providers`, `agent` |
| ingest | `src/bookmind/ingest/` | parser/OCR/parse cache | รู้จัก LLM |
| platform | `src/bookmind/platform/` | paths, SQLite, ไฟล์คลัง | รู้จัก agent |
| agent | `src/bookmind/agent/` | loop, guards, prompts, runner, spill | import `api` |
| tools | `src/bookmind/tools/` | registry + tool definitions (MCP-shaped) | import `api` |
| turn | `src/bookmind/turn/` | executor, approval, phases | ถูกข้ามเมื่อจะรัน tool |
| api | `src/bookmind/api/` | `/api/*` (เว็บเดิม) + `/v1/*` + `POST /mcp` | เรียก tool ตรง |
| mcp | `src/bookmind/mcp/` | JSON-RPC adapter | เรียก `rag` ตรง (ต้องผ่าน HTTP หรือ `Searcher`) |
| cli | `src/bookmind/cli/` | 8 คำสั่ง | เก็บ business logic ของตัวเอง |

### สัญญาที่สำคัญ

- **`rag/contract.py` — `Searcher`**: ค้น/อ่านคลัง คีย์ถาวรคือ `chunk_id` (int) · มีสอง implementation:
  `rag/service.RAGSearcher` (ในโปรเซส เจ้าของ store) และ `rag/remote.RemoteSearcher` (คุย `/v1`)
  `[n]` ที่คำตอบอ้างเป็นเรื่องของ session (`SourceRegistry`) ไม่ใช่ของสัญญานี้
- **`turn/approval.py` — `resolve_approval(name, args)`**: ทุก tool call ผ่านที่นี่ก่อนรัน
  (ห่อ tool ด้วย `ApprovalGuard` จึงไม่มีทางลัด) — tool อ่านอย่างเดียวผ่าน, ชื่อที่ไม่รู้จักถูกปฏิเสธ
- **`src/bookmind/api/routes/external.py` — `/v1`**: `chunk_id`/`doc_id` เป็นชื่อบนสาย · `/v1/search` ไม่เรียก LLM
- **`mcp/tools.py`** — หกเครื่องมือ: `search_books`, `read_book`, `list_books`, `book_outline`, `read_section`, `ask_bookmind`

## เก็บข้อมูลที่ไหน

| | |
|---|---|
| `BOOKMIND_HOME` | env → โฟลเดอร์ที่มี `pyproject.toml` (ไล่ขึ้นจาก cwd) → โฟลเดอร์ของแพ็กเกจ |
| `data/` | `bookmind.db` (SQLite: chats, documents, settings, providers), `uploads/`, `tmp/` |
| `storage/qdrant/` | Qdrant local mode — เวกเตอร์ + payload (ข้อความ + เอกสาร + section/page + `year`/`edition_status`/`family`/`valid_to`) |
| `storage/RAG_system.store.json` | ชื่อ collection ที่ index นี้อยู่ (ชื่อมีโมเดล+มิติ) |
| `storage/RAG_system_keyword.pkl` | สถานะ BM25 (สร้างใหม่ได้เองเมื่อเก่า) |
| `storage/RAG_system_docs.json` | chunk id → เอกสาร (doc_id/title/category/heading/section/page) |
| `storage/RAG_system_meta.json` | โมเดล/การตั้งค่าที่สร้าง index — มีไฟล์นี้ = index ใช้ได้ |
| `storage/parse_cache/` | ข้อความที่สกัดแล้ว (rebuild ไม่ต้อง parse PDF ใหม่) |

`QDRANT_URL` ตั้งเมื่อใดก็ใช้ Qdrant server แทน local mode — โค้ดเส้นเดียว ไม่ต้องแก้โค้ด

## ตัดสินใจที่เขียนไว้เพราะจะถูกถามซ้ำ

- **FAISS → Qdrant** (ผู้ใช้ออกแบบ): ได้ filter/payload/concurrency ระดับ DB โดยไม่ต้องมี container ในเครื่อง
  local mode เก็บใต้ `storage/` · collection ตั้งชื่อตามโมเดล+มิติ (เปลี่ยน embedder = collection ใหม่ ไม่ปนเวกเตอร์)
- **Metadata ยังอยู่ข้าง store** (docs json/keyword pkl) เพื่อคงพฤติกรรม retrieval เดิม (renumber ตอนลบเอกสาร,
  neighbors, outline) — การย้าย metadata เข้า payload อย่างเดียวเป็นงานถัดไป ไม่ใช่งานรอบนี้
- **MCP เป็น adapter ไม่ใช่แอป**: ต่อผ่าน HTTP เท่านั้น ด่านทุกอย่างจึงทำงานเหมือนคำขอจากเว็บ
  (`ask_bookmind` เป็นข้อยกเว้นเดียวที่ใช้ LLM ของ BookMind)
- **ฉบับ/ปี**: ตาราง `documents` เป็น ledger (`family`, `edition_year`, `edition_status`, `valid_to`, `content_hash`); index เป็น derived view ที่ overlay จาก ledger ตอนโหลด · ค่าเริ่ม: หนึ่งชุดฉบับต่อคำตอบ, ฉบับหมดอายุถูกกันแต่บอก — อ่าน [editions.md](editions.md)
- **ไม่มีคีย์/เรตต์ลิมิตในรอบนี้**: ฟัง `127.0.0.1` เท่านั้น (ผู้ใช้เลือก)

## พิสูจน์

```bash
.venv/bin/python -m pytest tests -q          # 371 ข้อ ไม่โหลดโมเดล ไม่ต้องมี Qdrant server
```
