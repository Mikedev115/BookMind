> ⚠️ **หมายเหตุ (v5.0):** เอกสารนี้เขียนขึ้นในสมัยสถาปัตยกรรมรุ่นก่อนเป็นหลัก (pipeline แบบ HyDE → ค้น → ตอบครั้งเดียว, Agentic แบบ decompose/evaluate,
> Sentence Compression, Gemini/Groq แบบ SDK) ซึ่ง **ถูกแทนที่แล้ว** ด้วย agent loop แบบเรียก tool ซ้ำได้ — ดู [agent_loop.md](agent_loop.md) และ [README](../README.md)
> ส่วนที่ยังใช้ได้: โครงสร้างข้อมูล/การ chunk, Hybrid search (Dense + BM25), Reranking, การจัดการเอกสาร (Admin). ส่วนที่ล้าสมัย: HyDE, Query Decomposer, Evaluator, Sentence Compression, Web search แบบ `duckduckgo_search`.
> ตรวจกับโค้ดที่รันอยู่ ณ 9 ธ.ค. 2026 (คอมมิต `d8f89d5`): §2 การอ่านไฟล์ และ §12 Configuration ตรงกับ `src/bookmind/config.py` — ไม่มี `config.py` ที่ root และไม่มีโฟลเดอร์ `core/` แล้ว · หัวข้อที่ติดป้าย "ของรุ่นก่อน" (§8.1, §16–§18, §20–§21, §25–§26) บรรยายดีไซน์ที่ไม่ได้อยู่ในโค้ดปัจจุบัน และอ้าง `core/query_decomposer.py`, `core/agent_memory.py`, `core/agentic_controller.py`, `core/evaluator.py` ซึ่งไม่มีอยู่ในโปรเจกต์ — อ่านเป็นประวัติ

# 📘 เอกสารอธิบายระบบ RAG อย่างละเอียด
# RAG System — Technical Documentation (v4.1)

> **v6 (ธ.ค. 2026):** โครงไฟล์ย้ายเข้าแพ็กเกจ `src/bookmind/` ทั้งหมด — แผนที่ชั้นและสัญญาระหว่างชั้นอยู่ที่ [architecture.md](architecture.md)
> ส่วน §11 (โครงสร้างไฟล์) ในเอกสารนี้เป็นของรุ่นก่อน ยึด architecture.md แทน
> ตัวเก็บเวกเตอร์เปลี่ยนจาก FAISS เป็น Qdrant (`src/bookmind/rag/stores/qdrant.py`) โดยคงพฤติกรรม retrieval เดิม
**Developed by [Aetox.dev](https://aetox.dev)**

> เอกสารฉบับนี้อธิบายระบบ RAG (Retrieval-Augmented Generation) **แบบ End-to-End** ตั้งแต่การอ่านไฟล์
> (parser slot + OCR), Chunking, Embedding, Hybrid Search, Adaptive Reranking, การวัดคุณภาพ retrieval,
> agent loop (`src/bookmind/agent/`) จนถึง Web UI · หัวข้อที่ขึ้นต้นว่า "**ของรุ่นก่อน**" หรือ
> "**ไม่มีในโค้ดปัจจุบัน**" เป็นประวัติของดีไซน์เดิม ไม่ใช่คำอธิบายโค้ดที่รันอยู่

---

## สารบัญ

1. [ภาพรวมระบบ](#1-ภาพรวมระบบ)
2. [Data Pipeline — การจัดการข้อมูล](#2-data-pipeline--การจัดการข้อมูล)
3. [Chunking — การแบ่งเอกสาร](#3-chunking--การแบ่งเอกสาร)
4. [Embedding — การแปลงข้อความเป็น Vector](#4-embedding--การแปลงข้อความเป็น-vector)
5. [Qdrant — ฐานข้อมูล Vector](#5-qdrant--ฐานข้อมูล-vector)
6. [BM25 — Keyword Search](#6-bm25--keyword-search)
7. [Hybrid Search — การค้นหาแบบผสม](#7-hybrid-search--การค้นหาแบบผสม)
8. [Reranker + Adaptive Reranking — การจัดอันดับซ้ำอัจฉริยะ](#8-reranker--adaptive-reranking--การจัดอันดับซ้ำอัจฉริยะ)
8.1. [Sentence-Level Context Compression — การบีบอัดระดับประโยค (NEW v4.0)](#81-sentence-level-context-compression--การบีบอัดระดับประโยค-new-v40)
9. [Search Pipeline แบบเต็ม](#9-search-pipeline-แบบเต็ม)
10. [วัดคุณภาพ retrieval — ใช้ตัวเลข ไม่ใช่ความรู้สึก](#10-วัดคุณภาพ-retrieval--ใช้ตัวเลข-ไม่ใช่ความรู้สึก)
11. [โครงสร้างไฟล์และหน้าที่ (Modular Design)](#11-โครงสร้างไฟล์และหน้าที่-modular-design)
12. [Configuration — การตั้งค่า](#12-configuration--การตั้งค่า)
13. [ทรัพยากรที่ใช้ (VRAM/RAM)](#13-ทรัพยากรที่ใช้-vramram)
14. [ข้อมูลโมเดล AI](#14-ข้อมูลโมเดล-ai)
15. [Flow Chart — ภาพรวมทุกขั้นตอน](#15-flow-chart--ภาพรวมทุกขั้นตอน)
16. [HyDE — Query Transform](#16-hyde--query-transform)
17. [Multi-Provider LLM Generation — Gemini, Ollama, Groq](#17-multi-provider-llm-generation--gemini-ollama-groq)
18. [Core Package — API Keys & Modules](#18-core-package--api-keys--modules)
19. [Web UI — FastAPI + SSE](#19-web-ui--fastapi--sse)
20. [🧠 Agentic RAG — Multi-hop Retrieval](#20--agentic-rag--multi-hop-retrieval)
21. [🧠 Agentic RAG — Multi-hop Retrieval (Modular)](#21--agentic-rag--multi-hop-retrieval-modular)
22. [🎭 Persona Management System](#22--persona-management-system)
23. [🌐 Web Search (DuckDuckGo)](#23--web-search-duckduckgo)
24. [📄 File Upload — ไฟล์แนบในแชต](#24--file-upload--ไฟล์แนบในแชต)
25. [🔀 Mutually Exclusive Pipeline (Architecture)](#25--mutually-exclusive-pipeline-architecture)
26. [🧠 Conversation Memory & Heuristic Fast-Path (v4.2)](#26--conversation-memory--heuristic-fast-path-v42)

---

## 1. ภาพรวมระบบ

### RAG คืออะไร?

**RAG (Retrieval-Augmented Generation)** คือสถาปัตยกรรม AI ที่แบ่งเป็น 2 ขั้นตอนหลัก:

1. **Retrieval (ค้นหา):** ค้นหาข้อมูลที่เกี่ยวข้องจากฐานความรู้
2. **Generation (สร้างคำตอบ):** ส่งข้อมูลที่ค้นเจอให้ LLM สรุปเป็นคำตอบ

> ⚠️ **แบบของรุ่นก่อน (v4.0)** — ปัจจุบันคือ agent loop ที่เรียก tool ซ้ำได้ (`src/bookmind/agent/`) ดู `docs/agent_loop.md`
> Classic: HyDE → Hybrid Search → Adaptive Reranking → Sentence Compression → Gemini Generation → Web UI
> 🧠 Agentic: Decompose → Multi-hop Search → Evaluate → Balanced Select → Compress → Generate

### ทำไมต้อง RAG?

| ปัญหาของ LLM ปกติ | RAG แก้ได้อย่างไร |
|-------------------|-----------------|
| ข้อมูลเก่า (training cutoff) | ค้นจากข้อมูลล่าสุดได้ |
| หลอน (Hallucination) | มีแหล่งอ้างอิงจริง |
| ไม่รู้ข้อมูลเฉพาะทาง | ค้นจากฐานความรู้ส่วนตัว |
| ข้อมูลส่วนตัวรั่วไหล | ข้อมูลอยู่ในเครื่องเท่านั้น |

---

## 2. Data Pipeline — การจัดการข้อมูล

### ข้อมูลต้นทาง

- `data/uploads/` — คลังจริง: ไฟล์ต้นฉบับตามที่ผู้ใช้อัปโหลด (PDF, DOCX, XLSX, PPTX, HTML, MD, TXT, JSON/JSONL)
- `data/tmp/` — ไฟล์แนบในแชต (ล้างเมื่อเก่า)
- `data/samples/` — ไฟล์ตัวอย่างสำหรับทดสอบตัวอ่าน

ระบบไม่แปลงทุกอย่างเป็น `.jsonl` ก่อน — เอกสารเข้าระบบตามฟอร์แมตเดิมของมัน

### ขั้นตอนการอ่านข้อมูล

```
data/uploads/book.pdf ──► src/bookmind/ingest: parse_file()  ──┐
                          parser slot + OCR + cache     │  blocks + toc + provenance
                                                         ├─► TextChunker (src/bookmind/rag/creator.py) ─► index
data/uploads/note.docx ─► DocumentLoader.load()  ──────┘
```

**สองทางเข้า บรรจบที่ TextChunker ตัวเดียว:**

1. **PDF → parser slot (`src/bookmind/ingest/`)** — `parse_file(path)` เลือกตัวอ่านตาม `PDF_PARSER` แล้วได้
   `ParsedDocument` เป็นรายการ Block (heading / paragraph / table / list / code / figure / caption)
   พร้อม `toc` และ `source` (parser, version, sha256, warnings)
2. **ฟอร์แมตอื่น → `DocumentLoader`** — .docx / .xlsx / .pptx / .html / .md / .txt / .jsonl ใช้ตัวเดิมใน
   `src/bookmind/ingest/loader.py`; ทั้งสองทางส่งต่อให้ `TextChunker` ใน `src/bookmind/rag/creator.py`

**ไฟล์ที่เกี่ยวข้อง:** `src/bookmind/ingest/router.py` → `parse_file()` (เลือก parser + cache + เตือนหน้าสแกน +
fallback) · `src/bookmind/ingest/registry.py` (ทะเบียน adapter — import ตอนใช้ครั้งแรก ไลบรารีที่ไม่ได้ติดตั้ง
จึงไม่กระทบตอน start) · `src/bookmind/ingest/adapters/` (`pymupdf_parser`, `docling_parser`, `tesseract_ocr`,
`typhoon_ocr`) · `src/bookmind/ingest/markdown.py` (blocks ↔ markdown) · ตัวขับคือ `RAGCreator.build_and_save()`
(เรียกผ่าน `bookmind index`)

### ตัวอ่านไฟล์ (parser slot)

| ค่า `PDF_PARSER` | อ่านอย่างไร | ต้องติดตั้ง |
|---|---|---|
| `pymupdf` (ค่าเริ่มต้น) | เร็ว ได้ข้อความ + bookmark; ตารางออกมาเป็นข้อความแบน | มีอยู่แล้ว |
| `docling` | ได้หัวข้อ ตาราง reading order เลขหน้า bbox และระดับหัวข้อ (heading hierarchy เปิดเป็นค่าเริ่มต้น); อ่าน .pdf และ .docx/.pptx/.xlsx/.html/.htm/.epub แบบมีโครงสร้าง | `pip install -e .[parsers]` (docling 2.155.0) |
| `auto` | probe PDF ด้วย PyMuPDF ก่อน (ไม่ render) — หน้าส่วนใหญ่ไม่มีข้อความ → ใช้ `PDF_PARSER_FOR_SCAN` | — |

- **`DOCLING_FORMATS`** (ค่าเริ่มต้นเปิด) — ให้ docling อ่าน .docx/.pptx/.xlsx/.html/.htm/.epub แทน `DocumentLoader`
  (ได้หัวข้อและตารางจริง); ปิดเมื่อไรฟอร์แมตเหล่านี้กลับไปใช้ loader เดิม
- **`PDF_FALLBACK`** (ค่าเริ่มต้น `pymupdf`) — ใช้เมื่อ parser ที่เลือกไม่ได้ติดตั้ง หรืออ่านไม่ได้รับข้อความ
  ระบบเขียน warning ลง `doc.source["warnings"]` ไม่ทำให้งานทั้งชุดพัง
- **`OCR_ENGINE`** = `none` (ค่าเริ่มต้น) / `typhoon` / `tesseract` — ทำงานกับไฟล์ที่ `text_ratio`
  ต่ำกว่า `OCR_MIN_TEXT_RATIO` (0.2) · `typhoon` คุยกับเซิร์ฟเวอร์ OpenAI-compatible ตาม
  `TYPHOON_OCR_BASE_URL` โดยไม่โหลดโมเดลลงโปรเซสนี้
- หน้า `/admin` บอกว่าแต่ละเล่มถูกอ่านด้วย parser ตัวไหน และสั่ง re-parse ได้

### Parse cache — `storage/parse_cache/`

ผลการอ่านเก็บเป็น JSON 1 ไฟล์ต่อ 1 คีย์: `sha256(เนื้อไฟล์) · parser+version · ocr+version · sha256(opts)`
(`src/bookmind/ingest/cache.py`) — ลอง parser หรือ OCR ตัวใหม่จึงไม่ต้อง embed ใหม่ทั้งคลัง; สลับกลับไปตัวเดิม
เจอของเดิมทันที · index สร้างใหม่จาก cache ก็ต่อเมื่อสั่ง re-index · ปิดได้ด้วย `PARSE_CACHE=false`

---

## 3. Chunking — การแบ่งเอกสาร

### ทำไมต้อง Chunk?

โมเดล embedding (ค่าเริ่มต้น Qwen3-Embedding-0.6B) ทำงานได้ดีที่สุดกับข้อความขนาด **~500 ตัวอักษร** ถ้าข้อความยาวเกินไป:
- Model จะ "เฉลี่ย" ความหมายจนไม่ชัดเจน
- ค้นหาไม่ตรงจุด (เจอเอกสารที่ "พอเกี่ยว" แต่ไม่ตรง)

ถ้าข้อความสั้นเกินไป:
- ขาดบริบท ไม่เข้าใจความหมาย

### Chunking Strategy ของระบบ

```
ต้นฉบับ (เนื้อหา 1 entry ใน JSONL):
┌─────────────────────────────────────────────────┐
│ [Atomic Habits]                                 │
│ กฎข้อที่ 1: ทำให้มันชัดเจน                        │
│                                                 │
│ การสร้างนิสัยที่ดีเริ่มต้นจากการทำให้สิ่งกระตุ้น   │
│ นั้นชัดเจน วิธีที่ดีที่สุดคือ...                   │
│ (ข้อความยาว 2,000 ตัวอักษร)                       │
└─────────────────────────────────────────────────┘
                    │
                    ▼  Chunker (500 chars, overlap 100)
    ┌──────────────────────────────────┐
    │ Chunk 1 (500 chars)             │
    │ [Atomic Habits]                 │
    │ กฎข้อที่ 1: ทำให้มันชัดเจน       │
    │ การสร้างนิสัยที่ดีเริ่มต้น...     │
    ├──────┤◄── overlap 100 chars     │
    │ Chunk 2 (500 chars)             │
    │ [Atomic Habits]                 │
    │ ...ต้นจากการทำให้สิ่งกระตุ้นนั้น  │
    │ ชัดเจน วิธีที่ดีที่สุดคือ...      │
    ├──────┤◄── overlap 100 chars     │
    │ Chunk 3 (500 chars)             │
    │ [Atomic Habits]                 │
    │ ...ที่สุดคือการใช้ implementation │
    │ intention โดยระบุว่า...          │
    └──────────────────────────────────┘
```

### Chunking Strategy: Iterative Sliding Window (v3.5)

ตัว chunker (`TextChunker` ใน `src/bookmind/rag/creator.py`) ตัดตาม**ขอบธรรมชาติของข้อความ** ไม่ตัดตามจำนวนอักขระล้วน ๆ เพื่อไม่ให้ chunk ขึ้นต้นด้วยครึ่งคำ (ภาษาไทยจะขึ้นต้นด้วยสระ/วรรณยุกต์ลอย ซึ่งทำให้ embedding เพี้ยนและข้อความอ้างอิงอ่านไม่รู้เรื่อง)

1. **แตกเป็นหน่วย (unit)** ไล่จากขอบใหญ่ไปเล็ก เฉพาะส่วนที่ยังยาวเกิน `CHUNK_SIZE`:
   1. **บรรทัด/ย่อหน้า (`\n`)** — รักษาบริบทได้ดีที่สุด
   2. **ประโยค** (หลัง `.` `!` `?` `。` `…`)
   3. **วลีที่คั่นด้วยช่องว่าง** (ภาษาไทยเขียนประโยค/วลีคั่นด้วยเว้นวรรค)
   4. **คำไทย** ด้วย `pythainlp` (newmm) สำหรับข้อความที่ไม่มีช่องว่างเลย
   5. **ตัดตามจำนวนอักขระ** — ทางเลือกสุดท้ายจริง ๆ และไม่เคยตัดกลาง cluster (สระ/วรรณยุกต์อยู่กับพยัญชนะเสมอ สระนำ เ แ โ ใ ไ ไม่ถูกทิ้งไว้ท้าย chunk)
2. **ยัดหน่วยลงใน chunk** ทีละหน่วยจนเต็ม `CHUNK_SIZE`
3. **หัวข้อ markdown (`#`)** เริ่ม chunk ใหม่ เมื่อ chunk ปัจจุบันมีเนื้อหาเกินหนึ่งในสามของขนาดแล้ว (และไม่พก overlap ข้ามหัวข้อ)
4. **No Truncation**: ทุกหน่วยถูกใส่ใน chunk อย่างน้อยหนึ่งอัน ไม่มีข้อความถูกทิ้ง

> เปลี่ยนวิธีตัดแล้ว chunk ของ index เดิมยังเป็นแบบเก่า — รัน `bookmind index --force` เพื่อสร้างใหม่

### Overlap คืออะไร?

**Overlap** = ส่วนที่ซ้ำกันระหว่าง chunk ต่อกัน (ประกอบจาก "หน่วยท้าย" ของ chunk ก่อนหน้าทั้งหน่วย จึงเริ่มที่ขอบคำเสมอ และไม่เกิน `CHUNK_OVERLAP`)

```
Chunk 1: [AAAAAAAAAA|BBBB]
                     ↕ overlap 100 chars
Chunk 2:            [BBBB|CCCCCCCCCC]
```

**ทำไมต้องมี Overlap?**
- ป้องกัน "ข้อมูลหาย" ตรงรอยตัด
- ถ้าคำตอบอยู่ตรงรอยต่อพอดี → ยังเจอใน chunk ใดเช่นหนึ่ง

### Metadata Prefix

ทุก chunk จะมี **ชื่อหนังสือ + หัวข้อ** แนบไว้ด้านบนเสมอ:

```
[Atomic Habits]              ← book_title
กฎข้อที่ 1: ทำให้มันชัดเจน    ← title
การสร้างนิสัยที่ดีเริ่มต้น...  ← content (chunked)
```

สิ่งนี้ช่วยให้:
- Embedding จับบริบท "หนังสือเล่มไหน" ได้
- BM25 ค้นชื่อหนังสือตรงๆ ได้

**ไฟล์ที่เกี่ยวข้อง:** `src/bookmind/rag/creator.py` → class `TextChunker`

**ค่าตั้ง:** `src/bookmind/config.py` → `CHUNK_SIZE = 500`, `CHUNK_OVERLAP = 100`

**Section ของทุก chunk:** แต่ละ chunk จำ section ที่ตัวเองอยู่ — `heading_path` (เช่น "บทที่ 3 > กฎข้อที่ 1"), `section_id` (วิ่งต่อเนื่องภายในเล่ม), `page_from`/`page_to` (`src/bookmind/rag/creator.py` → `TextChunker.chunk_blocks()`). PDF ที่มีแต่ bookmark ได้ section จาก สารบัญของ PyMuPDF (`_sections_from_toc()`) · สองค่านี้ทำให้ agent เรียก `book_outline` แล้วกระโดดไป `read_section` ได้ — index ที่สร้างก่อนมี section id ยังค้นได้ปกติ แต่สารบัญจะว่างจนกว่าจะ re-index

---

## 4. Embedding — การแปลงข้อความเป็น Vector

### หลักการ

**Embedding** คือการแปลงข้อความเป็น "เวกเตอร์ตัวเลข" ที่แทนความหมาย

```
"วิธีสร้างนิสัยที่ดี"  →  [0.0234, -0.1456, 0.3421, ..., 0.0891]
                            (1,024 มิติ)
```

ข้อความที่มีความหมายใกล้เคียงกัน → จะมี vector ที่ชี้ไปทิศทางเดียวกัน:

```
"วิธีสร้างนิสัยที่ดี"        → [0.82, 0.34, ...]  ─┐
"การพัฒนาพฤติกรรมประจำวัน"  → [0.80, 0.31, ...]  ─┤ ใกล้กัน!
                                                    │
"ราคาทองคำวันนี้"          → [-0.12, 0.95, ...] ─┘ ไกลมาก!
```

### โมเดลที่ใช้: `Qwen/Qwen3-Embedding-0.6B`

ค่าเริ่มต้นจริงในโค้ด: `src/bookmind/config.py` → `Qwen/Qwen3-Embedding-0.6B` (env `EMBEDDING_MODEL`; เปลี่ยนได้ที่ Settings → Embedding) · prefix ต่อตระกูลโมเดลจัดการใน `src/bookmind/rag/embedder.py` · เปลี่ยนโมเดลแล้วต้อง rebuild index (ระบบเตือน ไม่พังเงียบ)

**ตารางและ Deep Dive ด้านล่างเป็นของ `intfloat/multilingual-e5-large` ซึ่งเคยเป็นค่าเริ่มต้น — เก็บไว้เป็นประวัติ**

| คุณสมบัติ | รายละเอียด |
|-----------|-----------|
| Parameters | ~560 ล้าน |
| Dimension | 1,024 |
| ภาษา | 100+ ภาษา (รวมไทย) |
| Benchmark | MTEB Top-tier |
| ขนาด | ~2.2 GB |

### 🎓 Deep Dive: ทำไมเลือก E5-Large?

โมเดล Embedding มีหลายตัวเลือก — เช่น `all-MiniLM-L6` (เร็วแต่เล็ก), `BGE-M3` (ใหญ่มาก), `E5-Large` (สมดุล)

เราเลือก **E5-Large** เพราะ:

| ปัจจัย | E5-Large | MiniLM-L6 | BGE-M3 |
|--------|----------|-----------|--------|
| **ภาษาไทย** | ✅ ดีมาก | ❌ อ่อน | ✅ ดีมาก |
| **VRAM** | 2.2 GB | 0.3 GB | 4+ GB |
| **Dimension** | 1,024 | 384 | 1,024 |
| **ความแม่นยำ** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| **เข้ากับ RTX 4060** | ✅ พอดี | ✅ เหลือเยอะ | ⚠️ แน่นมาก |

**สรุป:** E5-Large เป็นจุดสมดุลที่ดีที่สุดระหว่างความแม่นยำและ VRAM

### 🎓 Deep Dive: Contrastive Learning คืออะไร?

E5 ถูกฝึกด้วย **Contrastive Learning** — วิธีการสอนโมเดลที่ชาญฉลาด:

```
หลักการ:
- ให้โมเดลดูคู่ข้อความ "ที่เกี่ยวกัน" (positive pair)
- และคู่ข้อความ "ที่ไม่เกี่ยว" (negative pair)
- สอนให้โมเดล ดัน positive ให้ใกล้กัน และ ผลัก negative ให้ไกลกัน

ตัวอย่าง (ขณะฝึก):
✅ Positive: ("วิธีสร้างนิสัย", "การพัฒนาพฤติกรรม") → ดันเข้าหากัน
❌ Negative: ("วิธีสร้างนิสัย", "ราคาทองคำ")     → ผลักออก

ผลลัพธ์:
- โมเดลเรียนรู้ "ความหมาย" ไม่ใช่แค่ "คำ"
- ข้อความที่หมายความเหมือนกันแต่ใช้คำต่างกัน → vector ใกล้กัน!
```

> 💡 **ทำไมถึงสำคัญ?** ถ้าใช้โมเดลที่ฝึกด้วย MLM (เช่น BERT ดิบ) แทน Contrastive Learning จะได้ embedding ที่ "คล้ายกันหมด" ไม่สามารถแยกแยะความหมายได้ดี — นี่คือเหตุผลที่เราไม่ใช้ BERT ดิบทำ Semantic Search

### E5 Prefix Convention

โมเดล E5 ใช้ prefix พิเศษเพื่อบอกว่าเป็น "เอกสาร" หรือ "คำถาม":

```python
# ตอนสร้าง index (เอกสาร)
"passage: [Atomic Habits]\nกฎข้อที่ 1..."

# ตอนค้นหา (คำถาม)
"query: วิธีสร้างนิสัยที่ดี"
```

สิ่งนี้ช่วยให้ model เข้าใจ "บทบาท" ของข้อความ → ให้ผลลัพธ์ดีขึ้น 10-15%

> 🎓 **เบื้องหลัง:** prefix นี้เป็นส่วนหนึ่งของ "Instruction-tuned Embedding" — โมเดลถูกฝึกให้เข้าใจว่า `query:` หมายถึง "คำถามที่ต้องการคำตอบ" และ `passage:` หมายถึง "เอกสารที่อาจมีคำตอบ" ช่วยให้ vector space จัดเรียงตัวได้สอดคล้องกับงาน retrieval มากขึ้น

### กระบวนการ Encoding

```
5,738 chunks
    │
    ▼  Batch encoding (batch_size=32)
    │
    ├── Batch 1: chunks[0:32]    → embeddings[0:32]
    ├── Batch 2: chunks[32:64]   → embeddings[32:64]
    ├── ...
    └── Batch 180: chunks[5728:5738] → embeddings[5728:5738]
    │
    ▼
Matrix: (5,738 × 1,024) float32
= ~23.5 MB ข้อมูล vector
```

**ไฟล์ที่เกี่ยวข้อง:** `src/bookmind/rag/creator.py` → `build_and_save()` ใช้ `model.encode()`

---

## 5. Qdrant — ฐานข้อมูล Vector

> ก่อน v6 ชั้นนี้ใช้ FAISS (`IndexFlatIP` บน GPU) — v6 เปลี่ยนเป็น Qdrant โดยคงพฤติกรรม retrieval เดิม
> สัญญาของชั้นนี้และที่อยู่ไฟล์อยู่ที่ [architecture.md](architecture.md) §เก็บข้อมูลที่ไหน

### Qdrant คืออะไร?

**Qdrant** เป็นฐานข้อมูลเวกเตอร์ที่เก็บเวกเตอร์พร้อม payload ของมันไว้ด้วยกัน — ค้นด้วยระยะที่กำหนด แล้วกรองด้วย payload ได้ในคำสั่งเดียว

> 🎓 **Vector database ต่างจากไลบรารีค้นเวกเตอร์อย่างไร:** ไลบรารีอย่าง FAISS เก็บเฉพาะเวกเตอร์ ให้เราจัดการข้อความและ metadata เอง; ฐานข้อมูลเวกเตอร์เก็บทั้งสองอย่างและมี filter/payload/concurrency ในตัวเอง — BookMind จึงย้าย metadata บางส่วนลง payload

### ที่ BookMind ใช้

| คุณสมบัติ | ค่า |
|-----------|-----|
| โหมด | local mode — `qdrant-client` เปิดฐานข้อมูลจากโฟลเดอร์บนดิสก์เอง ไม่ต้องมี container |
| ระยะ (distance) | `COSINE` (`src/bookmind/rag/stores/qdrant.py`) |
| ชื่อ collection | มาจากโมเดล embedding + มิติ เช่น `rag_system_qwen_qwen3_embedding_0_6b_1024` |
| payload | ข้อความ + doc/title/category/heading/section/page + `year`/`edition_status`/`family`/`valid_to` |
| ตั้ง `QDRANT_URL` | สลับไปใช้ Qdrant server ด้วยโค้ดเส้นเดียวกัน |

เปลี่ยน embedder = collection ใหม่ (ชื่อมีโมเดล+มิติ) — เวกเตอร์ของสองโมเดลจึงไม่ปนกัน

### ไฟล์ที่บันทึก

```
storage/
├── qdrant/                     # เวกเตอร์ + payload (local mode)
├── RAG_system.store.json       # ชื่อ collection ที่ index นี้อยู่
├── RAG_system_docs.json        # chunk id → เอกสาร
├── RAG_system_keyword.pkl      # สถานะ BM25
└── RAG_system_meta.json        # โมเดล/ค่าตั้งที่สร้าง index (มีไฟล์นี้ = index ใช้ได้)
```

### local mode ล็อกโฟลเดอร์ — เปิดได้ทีละโปรเซส

`bookmind serve` เป็นเจ้าของ store แต่ผู้เดียว (qdrant-client issue #765) · คำสั่งอื่นที่เปิดพร้อมกันจะได้ข้อความไทย
บอกให้ใช้ `--via` หรือปิด service ก่อน — ไม่ใช่ traceback และไม่มีอะไรถูกเขียนทับ

> ตัวเลข GPU/Inner Product ของ FAISS ที่เคยอยู่ในหัวข้อนี้ใช้กับ Qdrant local mode ไม่ได้ (ค้นบน CPU) —
> ถ้าต้องเทียบความเร็ว ให้วัดจาก `took_ms` ของ `/v1/search` บนคลังจริง

---

## 6. BM25 — Keyword Search

### BM25 คืออะไร?

**BM25 (Best Matching 25)** เป็นอัลกอริทึมค้นหาแบบ keyword ที่ดีที่สุด (คิดค้นปี 1994 แต่ยังใช้กันทั่วโลก)

### หลักการทำงาน

BM25 ให้คะแนนเอกสารตาม 3 ปัจจัย:

```
Score = TF × IDF × Length_Normalization
```

| ปัจจัย | ความหมาย | ตัวอย่าง |
|--------|---------|---------|
| **TF** (Term Frequency) | คำนี้ปรากฏในเอกสารกี่ครั้ง | "นิสัย" ปรากฏ 5 ครั้ง → คะแนนสูง |
| **IDF** (Inverse Document Frequency) | คำนี้หายากแค่ไหนในทุกเอกสาร | "Atomic Habits" อยู่แค่ไม่กี่ chunk → คะแนนสูง |
| **Length Norm** | ปรับตามความยาวเอกสาร | เอกสารสั้นที่มีคำตรง → ได้คะแนนมากกว่าเอกสารยาว |

### ตัวอย่างจริง

```
Query: "Atomic Habits"

Chunk A: "[Atomic Habits] กฎข้อที่ 1..."
  → TF: "Atomic" ✅ "Habits" ✅
  → IDF: คำว่า "Atomic Habits" หายาก → คะแนนสูงมาก!
  → Score: 8.5

Chunk B: "[สามก๊ก] กลยุทธ์สงคราม..."
  → TF: ไม่มีคำตรงกันเลย
  → Score: 0.0
```

### Tokenization สำหรับภาษาไทย

เนื่องจากภาษาไทยไม่มีช่องว่างระหว่างคำ ตัวตัดคำเริ่มต้นคือ **`auto`** (`KEYWORD_TOKENIZER=auto`) — แยกข้อความตาม
ชุดตัวอักษร (script) แล้วตัดแต่ละท่อนตามภาษาของมัน:

- **ไทย** → `pythainlp` newmm (ถ้าไม่ได้ติดตั้ง pythainlp จะใช้ 3-gram ของท่อนนั้นแทน — ใช้ได้เสมอ)
- **CJK** (จีน/ญี่ปุ่น/เกาหลี) → character 3-gram แบบทับซ้อน
- **ละติน/ASCII** → คำเต็มตัวพิมพ์เล็ก · อักษรอื่น → ทั้งคำ

ตัวเลือกอื่น: `thai-newmm` (ไทย+อังกฤษเท่านั้น), `char-ngram` (ไม่ต้องพึ่งไลบรารี), `simple` (ไม่ตัดไทย)

**ตัวอย่าง (`auto`):**
```
Input:  "[Atomic Habits] กฎข้อที่ 1: ทำให้มันชัดเจน"
Tokens: ["atomic", "habits", "กฎ", "ข้อ", "ชัดเจน"]     # คำหยุด (stopword) และคำ 1 ตัวอักษรถูกตัดออก
```

> 📝 **หมายเหตุ:** เปลี่ยน `KEYWORD_TOKENIZER` แล้วระบบ re-tokenize เฉพาะ BM25 จากข้อความใน index
> (สร้าง index คำใหม่ ไม่ embed ใหม่) — embedding และเวกเตอร์ไม่ถูกแตะ

**ไฟล์ที่เกี่ยวข้อง:** `src/bookmind/rag/tokenizer.py` → `tokenize_thai()` / `tokenize_thai_newmm()` (ลงทะเบียนผ่าน `register_tokenizer`) · `src/bookmind/rag/keyword.py` → `BM25Retriever.search()`

---

## 7. Hybrid Search — การค้นหาแบบผสม

### ทำไมต้อง Hybrid?

| สถานการณ์ | Dense Search | BM25 | Hybrid |
|-----------|-------------|------|--------|
| "วิธีสร้างนิสัย" | ✅ เข้าใจความหมาย | ⚠️ อาจไม่มีคำตรง | ✅ |
| "Atomic Habits" | ⚠️ อาจเจอหนังสืออื่น | ✅ จับชื่อตรง | ✅ |
| "Jensen Huang พูดอะไร" | ⚠️ | ✅ จับชื่อคน | ✅ |
| "ปรัชญาเรื่องการลงทุน" | ✅ จับความหมายนามธรรม | ❌ | ✅ |

**Hybrid = ได้ข้อดีของทั้งสองโลก**

### วิธีรวมคะแนน

```
Query: "Atomic Habits สอนอะไร"
                │
        ┌───────┴───────┐
        ▼               ▼
   Dense Search     BM25 Search
   (Qdrant)         (rank-bm25)
        │               │
        ▼               ▼
   Raw Scores       Raw Scores
   [0.85, 0.72,    [8.5, 0.0,
    0.68, 0.45]     6.2, 3.1]
        │               │
        ▼               ▼
   Normalize 0-1    Normalize 0-1
   [1.0, 0.68,     [1.0, 0.0,
    0.58, 0.0]      0.73, 0.36]
        │               │
        └───────┬───────┘
                ▼
        Weighted Merge
        Dense × 0.7 + BM25 × 0.3
        │
        ▼
   [1.0×0.7 + 1.0×0.3 = 1.00,    ← Chunk A (ทั้งคู่เห็นด้วย!)
    0.68×0.7 + 0.0×0.3 = 0.48,
    0.58×0.7 + 0.73×0.3 = 0.63,  ← Chunk C (BM25 ช่วยดันขึ้น!)
    0.0×0.7 + 0.36×0.3 = 0.11]
```

### Weight ที่ใช้

| Weight | ค่า | เหตุผล |
|--------|-----|--------|
| `HYBRID_DENSE_WEIGHT` | **0.7** | ข้อมูลเป็นหนังสือ → ความหมายสำคัญกว่าคำตรง |
| `HYBRID_BM25_WEIGHT` | **0.3** | สำรองไว้จับชื่อเฉพาะ |

> 💡 **Tuning Tip:** ถ้าข้อมูลมีชื่อเฉพาะเยอะ (เช่น FAQ, glossary) → เพิ่ม BM25 เป็น 0.4-0.5

### Score Normalization

ก่อนรวม Dense + BM25 ต้อง **normalize** ก่อน เพราะ:
- Dense scores: อยู่ในช่วง 0–1 (cosine similarity)
- BM25 scores: อยู่ในช่วง 0–∞ (ไม่มีขอบเขต)

**วิธี: Min-Max Normalization**
```
normalized = (score - min) / (max - min)
```

ทำให้ทั้งสองอยู่ในช่วง 0–1 ก่อนรวมด้วย weight

**ไฟล์ที่เกี่ยวข้อง:** `src/bookmind/rag/base_search.py` → `hybrid_merge()`, `normalize_scores()`

**ค่าตั้ง:** `src/bookmind/config.py` → `HYBRID_DENSE_WEIGHT`, `HYBRID_BM25_WEIGHT`

---

## 8. Reranker + Adaptive Reranking — การจัดอันดับซ้ำอัจฉริยะ

### ทำไมต้อง Rerank?

**ปัญหาของ Stage 1 (Retrieval):**
- Dense Search ใช้ **Bi-Encoder** — encode query กับ document แยกกัน → เร็ว แต่ไม่แม่นที่สุด
- BM25 นับแค่คำ → ไม่เข้าใจบริบท

**Reranker ใช้ Cross-Encoder** — ให้คะแนนคู่ (query, document) พร้อมกัน:

```
Bi-Encoder (Stage 1):              Cross-Encoder (Stage 2):

 Query → [Encoder] → vec_q          Query ──┐
                      ↕ similarity           ├→ [Encoder] → Score
 Doc   → [Encoder] → vec_d          Doc   ──┘

 เร็ว แต่ไม่แม่น 100%              ช้ากว่า แต่แม่นมาก!
```

### ทำไม Cross-Encoder แม่นกว่า?

เพราะมัน "อ่าน" query และ document **พร้อมกัน** ทำให้เข้าใจ:
- คำไหนในเอกสาร "ตอบ" คำถามโดยตรง
- บริบทรอบข้างของคำ
- ความสัมพันธ์ระหว่างคำถามกับเนื้อหา

### โมเดลที่ใช้: `Qwen/Qwen3-Reranker-0.6B`

ค่าเริ่มต้นจริงในโค้ด: `src/bookmind/config.py` → `Qwen/Qwen3-Reranker-0.6B` (env `RERANKER_MODEL`) · ความยาวสูงสุด `RERANKER_MAX_LENGTH` (512) · จะ rerank หรือไม่ขึ้นกับ `RERANK_MODE` (`auto` / `always` / `never`)

**ตารางด้านล่างเป็นของ `BAAI/bge-reranker-v2-m3` ซึ่งเคยเป็นค่าเริ่มต้น — เก็บไว้เป็นประวัติ**

| คุณสมบัติ | รายละเอียด |
|-----------|-----------|
| Architecture | XLM-RoBERTa (Cross-Encoder) |
| Parameters | ~568 ล้าน |
| ภาษา | 100+ ภาษา (รวมไทย) |
| Version | v2-m3 (ล่าสุด, multilingual) |
| ขนาด | ~2.2 GB |

### กระบวนการ Reranking

```
จาก Hybrid Merge: 10 candidates
    │
    ▼  สร้างคู่ (query, doc) ทุกคู่
    │
    ├── (query, chunk_A) → Score: 0.92
    ├── (query, chunk_C) → Score: 0.87
    ├── (query, chunk_B) → Score: 0.45
    ├── ...
    │
    ▼  Sort by score (descending)
    │
    Top-5 Final Results
```

### Adaptive Reranking — ข้าม Reranker เมื่อไม่จำเป็น

ระบบ production ระดับโลกไม่ได้ rerank ทุก query — มันตรวจสอบก่อนว่า "จำเป็นไหม?"

**หลักการ:** ถ้า Hybrid Search ให้ผลลัพธ์ที่ **Top-1 ทิ้งห่าง Top-2 มาก** (score gap สูง) แสดงว่าผลลัพธ์ชัดเจนอยู่แล้ว → ข้าม Reranker ได้

```
Hybrid Merge Scores
        │
        ▼
   Gap = Top-1 - Top-2
        │
   ┌────┴────┐
   ▼         ▼
 Gap > 0.15  Gap ≤ 0.15
 (ชัดเจน)    (กำกวม)
   │         │
   ▼         ▼
 ⚡ Skip     🔬 Rerank
 ~15ms      ~300ms
```

### ผลทดสอบจริง (Benchmark)

| Query | Gap | Mode | เวลา | ทำไม? |
|-------|-----|------|------|-------|
| "Atomic Habits สอนอะไร..." | 0.032 | 🔬 Rerank | 0.576s | หลาย chunk ของเล่มเดียวกันแข่งกัน |
| "Rich Dad Poor Dad..." | 0.248 | ⚡ Skip | **0.020s** | ชัดเจน → ข้ามได้ |
| "วิธีเจรจาต่อรอง" | 0.428 | ⚡ Skip | **0.015s** | Top-1 ทิ้งห่างมาก |
| "วิธีฝึกสมาธิ..." | 0.092 | 🔬 Rerank | 0.190s | หลายหนังสือเกี่ยวข้องพอๆ กัน |
| "ซุนวูสอนอะไร..." | 0.175 | ⚡ Skip | **0.015s** | ซุนวูชัดเจน |

**ผลสรุป:** 3 ใน 5 queries ข้าม Reranker ได้ = ประหยัด GPU ~60% โดยไม่เสียความแม่นยำ

> 💡 **Tuning Tip:**
> - `RERANK_SCORE_GAP = 0.10` → rerank บ่อยขึ้น (แม่นกว่า แต่ช้ากว่า)
> - `RERANK_SCORE_GAP = 0.20` → skip บ่อยขึ้น (เร็วกว่า แต่เสี่ยงกว่า)
> - `RERANK_SCORE_GAP = 0.00` → rerank ทุกครั้ง (ปิด Adaptive)

**ไฟล์ที่เกี่ยวข้อง:** `src/bookmind/rag/reranker.py` → `should_rerank()` · `src/bookmind/rag/pipeline.py` → `RetrievalPipeline._search_ids()` (จุดที่เรียกใช้จริง)

**ค่าตั้ง:** `src/bookmind/config.py` → `RERANK_SCORE_GAP = 0.15`

---

## 8.1 Sentence-Level Context Compression — การบีบอัดระดับประโยค (NEW v4.0)

> **ไม่มีในโค้ดปัจจุบัน** — บรรยายของรุ่นก่อน เก็บไว้เป็นประวัติ

### ทำไมต้องบีบอัด Context?
ระบบ RAG ทั่วไปส่ง Chunk ดิบทั้งก้อนให้ Generator โมเดล ทำให้โมเดลได้รับ Context มากเกินไปและอาจตอบยาวเกินความจำเป็น ระบบจึงทำ Compression ก่อนถึงโมเดล โดยใช้ Infrastructure ที่มีอยู่แล้วทั้งหมด ไม่เพิ่ม API call หรือโหลดโมเดลใหม่

### อัลกอริทึมการทำงาน (Pipeline ใหม่)
1. **Sentence Splitting (การตัดประโยค):** ตัด Chunk ที่ค้นเจอออกเป็นประโยคย่อยๆ โดยรองรับทั้งภาษาไทยและอังกฤษ (รองรับการตัดด้วย `\n`, `.`, `/`, `-`)
2. **Coarse Filtering (Embedding Filter):** นำทุกประโยคมา Encode ด้วย `e5-large` (โมเดลเดิมที่โหลดอยู่แล้ว) แล้วคำนวณ Cosine Similarity กับ Query ตัดประโยคที่คะแนนต่ำกว่า `0.45` (ค่าตั้งต้น) ออก
3. **Fine Filtering (Reranker Score):** นำประโยคที่รอดมาจัดอันดับซ้ำด้วย `bge-reranker-v2-m3` (Cross-Encoder โมเดลเดิม) เพื่อดูว่าประโยคไหนตอบคำถามได้ตรงที่สุด
4. **Dynamic Top-N Selector:** เลือกประโยคที่ดีที่สุดส่งให้โมเดลตามความซับซ้อนของคำถาม (Simple: 5 ประโยค, Complex: 12 ประโยค)

### ผลลัพธ์
- **Token ลดลง:** 40-60% เฉลี่ย
- **Latency เพิ่มขึ้น:** เพียง ~60-120ms (แลกกับ Context ที่สะอาดขึ้นมาก)

---

## 9. Search Pipeline แบบเต็ม

### End-to-End Flow

```
User: "Atomic Habits สอนวิธีสร้างนิสัยอย่างไร"
│
▼ Stage 1a: Dense Search (GPU)
│  query → โมเดล embedding (Qwen3-Embedding-0.6B) → query_vector
│  query_vector × Qdrant collection → Top 10 (by cosine similarity)
│  ⏱️ ~5ms
│
▼ Stage 1b: BM25 Search (CPU)
│  query → tokenize → ["atomic", "habits", "สอน", "วิธี", "สร้าง", "นิสัย"]
│  BM25.get_scores(tokens) → Top 10 (by TF-IDF)
│  ⏱️ ~1ms
│
▼ Stage 2: Score Merge
│  Dense scores: normalize to 0-1, weight × 0.7
│  BM25 scores:  normalize to 0-1, weight × 0.3
│  merged = dense + bm25 → Top 10 unique candidates  (HYBRID_MERGE: weighted / rrf)
│  กรอง doc/category (ถ้าส่งมา) ตั้งแต่ Stage 1 — ก่อนถึงขั้นนี้
│  ⏱️ ~0.1ms
│
▼ Stage 3: Adaptive Reranking Decision
│  gap = Top-1 score - Top-2 score
│  ┌──────────────────────────┐
│  │ gap > 0.15 → ⚡ Skip!   │  ← Fast mode (~15ms total)
│  │ gap ≤ 0.15 → 🔬 Rerank │  ← Precision mode (~300ms)
│  └──────────────────────────┘
│  If Reranking: 10 pairs → reranker (Qwen3-Reranker-0.6B).score()
│  ⏱️ ~0ms (skip) or ~300ms (rerank)
│
▼ Stage 3.5: Diversity cap (ถ้าตั้ง)
│  DIVERSITY_MAX_PER_DOC > 0 → จำกัด passage ต่อเล่ม
│  0 (ค่าเริ่มต้น) = ไม่จำกัด
│
▼ Stage 4: Threshold + metadata
│  ตัดผลที่คะแนนต่ำกว่า RELEVANCE_THRESHOLD (0.15) — โหมด rrf ไม่ใช้ threshold
│  ผลแต่ละชิ้นพก doc/title + section_id/page ไว้ให้ cite เป็น [n]
│
▼ Output
│  [1] (Score: 0.99) [Atomic Habits] สรุป: กุญแจสู่การเปลี่ยนแปลง...
│  [2] (Score: 0.98) [Atomic Habits] เกริ่นนำ: พลังของนิสัยอะตอม...
│  ...
│
⏱️ Total: ~60-150ms (clear) or ~400-600ms (ambiguous)
```

> เวลา (ms) ในภาพนี้วัดจากคู่โมเดลรุ่นก่อน — ยังไม่ได้วัดซ้ำหลังเปลี่ยนเป็น Qwen3 0.6B

---

## 10. วัดคุณภาพ retrieval — ใช้ตัวเลข ไม่ใช่ความรู้สึก

แก้ chunk / hybrid / rerank แล้ว "รู้สึกว่าดีขึ้น" ไม่ใช่หลักฐาน สามสคริปต์นี้ให้ตัวเลขที่เทียบข้ามรุ่นได้

| เครื่องมือ | ทำอะไร |
|---|---|
| `scripts/eval_retrieval.py` | รัน `eval/golden.jsonl` กับ index ที่มีอยู่ พิมพ์ตารางรายเคส + สรุป (`--k`, `--limit`, `--json`, `--out`) |
| `scripts/eval_sweep.py` | รัน golden set หลาย policy (`HYBRID_MERGE` × `RERANK_MODE`) ออกมาเป็นตารางเดียว — ใช้ตัดสินว่าจะเปลี่ยนค่าเริ่มต้นไหม |
| `scripts/eval_parsers.py` | เทียบตัวอ่าน/OCR บนไฟล์ชุดเดียวกัน: หน้า, ตัวอักษร, สัดส่วนภาษาไทย, จำนวนหัวข้อ/ตาราง, วินาทีต่อหน้า |

**ตัวเลขที่วัด** (`src/bookmind/evaluation/metrics.py`):

| ค่า | ความหมาย |
|---|---|
| `hit@k` | มีเล่มที่คำตอบต้องอ้างถึงโผล่ใน top-k ไหม |
| `doc_coverage` | สัดส่วนของเล่มที่ต้องอ้างถึงซึ่งโผล่ใน top-k (คำถามเปรียบเทียบมี 2–3 เล่ม) |
| `MRR` | 1/อันดับของผลแรกที่มาจากเล่มที่ถูก |
| `term_hit` | มีคำสำคัญอย่างน้อยหนึ่งคำใน top-k ไหม (ตัวช่วย ไม่ใช่เกณฑ์ตัดสิน) |

`eval/golden.jsonl` 1 บรรทัด = 1 เคส `{"id","question","expected_docs":[...],"expected_terms":[...]}` —
`expected_docs` เทียบกับชื่อเล่มแบบ substring ไม่สนตัวพิมพ์ ต้องปรับให้ตรงชื่อไฟล์จริงใน `data/uploads/`
ไม่งั้น hit เป็น 0 ทั้งที่ retrieval ทำงานถูก · หลักที่ควรยึด: เก็บผลก่อนแก้ (`--out storage/eval/before.json`)
แล้วเทียบกับหลังแก้, เปลี่ยนทีละอย่าง, ตัวเลขแย่ลง = ย้อนกลับ ไม่ใช่ปรับธรেশโฮลด์ให้ดูดี —
รายละเอียดใน `eval/README.md`

---

## 11. โครงสร้างไฟล์และหน้าที่ (Modular Design)

> **ของรุ่นก่อน** — แผนผังในหัวข้อนี้เป็นของ v5 · แผนที่จริง (แพ็กเกจ `src/bookmind/`) อยู่ที่ [architecture.md](architecture.md)

ระบบถูกออกแบบใหม่เป็น **Modular & Service-Oriented Architecture** เพื่อแยกความรับผิดชอบ (Separation of Concerns) ให้ชัดเจน:

```
BookMind/
│
├── bookmind serve           🚀 Entry Point: FastAPI App + mount router/static
├── config.py               ⚙️ Global Config: paths (BASE_DIR จาก __file__), ชื่อ index, ค่า tuning ของ retrieval
├── src/bookmind/rag/creator.py          🔨 Index Builder: chunking + embedding + เขียน FAISS/BM25 index
├── src/bookmind/rag/service.py         🔍 Facade ของชั้น RAG: RAGSearcher (load index, search, neighbors)
├── bookmind index          ▶️  CLI: สร้าง/rebuild index จาก data/uploads
├── run_all.sh              🚀 เปิด service
│
├── api/                    🌐 API Layer (Interface)
│   ├── routes/             📄 Routers: chat, admin, providers, rag_models
│   └── sse_handlers.py     ⚡ SSE Handlers: ส่ง event ของ agent แบบ streaming
│
├── services/               🧠 Service Layer (Orchestration)
│   ├── chat_service.py     รัน agent runner ใน worker thread แล้ว relay event ผ่าน queue
│   └── persona_service.py  จัดการ persona (core/prompts/personas.json)
│
├── core/                   📦 Core Engine Modules (Business Logic)
│   ├── agent/              🔁 Agent loop: loop, guards, spill, prompts, runner, tools/
│   ├── retrieval/          🔍 Retrieval Pipeline: แยกขั้นตอน Search ออกเป็นโมดูลย่อย
│   │   ├── tokenizer.py    ตัดคำไทย/อังกฤษ (thai-newmm / char-ngram / simple)
│   │   ├── base_search.py  Dense search + normalize_scores / hybrid_merge
│   │   ├── keyword.py      BM25Retriever
│   │   ├── embedder.py      โหลดโมเดล embedding + prefix ตามตระกูลโมเดล
│   │   ├── reranker.py     should_rerank + CrossEncoderReranker
│   │   ├── index_meta.py   layout ของไฟล์ index + ตรวจความเข้ากันของ embedding
│   │   └── pipeline.py     ควบคุมลำดับการค้นหา (Dense + BM25 + Rerank)
│   │
│   ├── llm/                🤖 LLM Providers: registry + manager + client ของแต่ละ api_format
│   │   ├── registry.py     ทะเบียน provider (SQLite) + คีย์จาก env <PROVIDER_ID>_API_KEYS
│   │   ├── manager.py      สลับ provider/โมเดล
│   │   ├── openai_chat/ · openai_responses/ · anthropic_messages/ · llamacpp/ · ollama/
│   │   └── shared/         base client, http, tool stream, prompt cache, types
│   │
│   ├── prompts/            📜 persona ของระบบ (personas.json)
│   ├── key_manager.py      🔑 จัดการ API Keys แบบ Round-robin
│   ├── database.py         💾 SQLite: chats, messages, settings, documents, providers
│   ├── ingestor.py         📥 อัปโหลด/ลบเอกสาร ให้ index, ไฟล์ และ DB ตรงกัน
│   ├── ingest/             📥 ตัวอ่านไฟล์: router, registry, cache, markdown, types
│   │   └── adapters/       pymupdf_parser · docling_parser · tesseract_ocr · typhoon_ocr
│   ├── eval/               📊 golden set + metrics (hit@k, doc_coverage, MRR)
│   ├── library.py          📂 ที่อยู่ของไฟล์: data/uploads (คลัง) · data/tmp (ไฟล์แนบแชต)
│   └── document_loader.py  📄 รองรับการโหลดไฟล์หลากหลายฟอร์แมต
│
├── scripts/                🧪 CLI วัด/ซ่อม: eval_retrieval · eval_sweep · eval_parsers · search_cli
├── eval/                   📋 golden.jsonl + README (ชุดคำถามมาตรฐาน)
│
├── storage/                💾 index (faiss/pkl/json) · parse_cache/ · eval/
│
└── web/                    🎨 Frontend: HTML + static/css + static/js (Dark Theme)
```

### ความสัมพันธ์ระหว่างโมดูล (Data Flow)

```mermaid
graph LR
    API[api/routes] --> SERVICE[services/chat_service]
    SERVICE --> RUNNER[src/bookmind/agent/runner]
    RUNNER --> LOOP[src/bookmind/agent/loop]
    LOOP --> TOOLS[src/bookmind/agent/tools]
    TOOLS --> RETRIEVAL[src/bookmind/rag/pipeline]
    LOOP --> MANAGER[src/bookmind/providers/manager]
    MANAGER --> REGISTRY[src/bookmind/providers/registry]
    REGISTRY --> CLIENTS[openai_chat / openai_responses / anthropic_messages / llamacpp / ollama]
```

**หลักการออกแบบ:**
- **Model Independence (Agnostic):** ระบบไม่ได้ผูกติดกับโมเดลเดียว มี `llm_manager` ทำหน้าที่เป็น Gateway เชื่อมต่อได้ทุกค่าย
- **Separation of Concerns:** แยก API, Business Logic, และ Data Access ออกจากกันเด็ดขาด
- **Modularity:** แต่ละโฟลเดอร์ทำงานเฉพาะด้าน สามารถเปลี่ยนโมดูลหนึ่งโดยไม่กระทบส่วนอื่น
- **Single Responsibility:** หนึ่งไฟล์ทำหน้าที่เพียงอย่างเดียว (เช่น `src/bookmind/rag/pipeline.py` คิดเรื่องค้นหา ไม่ยุ่งกับ UI)

---

## 12. Configuration — การตั้งค่า

ค่า config อยู่ใน `src/bookmind/config.py` ที่เดียว อ่านผ่าน `__getattr__` (ไม่มีคลาส Singleton และไม่มี `config.py` ที่ root) ลำดับเดียวกันทุกค่า: **DB (หน้า Settings) → env → default** — ค่าว่างถือว่า "ไม่ได้ตั้ง"

### 1) ค่าปรับ retrieval — `_DEFAULTS`

| ชื่อ | ค่าเริ่มต้น | ความหมาย |
|---|---|---|
| `CHUNK_SIZE` | 500 | ตัวอักษรต่อ chunk |
| `CHUNK_OVERLAP` | 100 | ส่วนซ้ำระหว่าง chunk |
| `HYBRID_DENSE_WEIGHT` | 0.7 | น้ำหนัก dense ตอน merge แบบ weighted |
| `HYBRID_BM25_WEIGHT` | 0.3 | น้ำหนัก BM25 |
| `RERANK_SCORE_GAP` | 0.15 | ช่องว่างคะแนนที่ทำให้ข้าม reranker (โหมด `auto`) |
| `TOP_K_RETRIEVAL` | 10 | จำนวน candidate ก่อน rerank |
| `TOP_K_DISPLAY` | 5 | จำนวนผลลัพธ์สุดท้าย |
| `RELEVANCE_THRESHOLD` | 0.15 | คะแนนต่ำกว่านี้ถูกตัดออก |
| `BATCH_SIZE` | 32 | batch ตอน embed |

### 2) ค่าที่ปรับได้จากหน้า Settings — `_MANAGED`

แต่ละคีย์ประกาศเป็น `(db key, env var, default, caster)`; `resolve_managed_with_source()` คืนค่า
พร้อมที่มา (`db` / `env` / `default`) ซึ่งหน้า Settings ใช้แสดงว่าใครเป็นคนตั้ง

| ตั้งอะไร | env var | ค่าเริ่มต้น |
|---|---|---|
| โมเดล embedding | `EMBEDDING_MODEL` | `Qwen/Qwen3-Embedding-0.6B` |
| โมเดล reranker | `RERANKER_MODEL` | `Qwen/Qwen3-Reranker-0.6B` |
| device และ VRAM | `RAG_DEVICE` · `MIN_FREE_VRAM_GB` | `auto` · `2.0` |
| keyword slot | `KEYWORD_RETRIEVER` · `BM25_VARIANT` · `BM25_K1` · `BM25_B` · `KEYWORD_TOKENIZER` | `bm25` · `okapi` · `1.5` · `0.75` · `auto` (ไทย newmm + CJK 3-gram + ละตินคำเต็ม) |
| การรวมผล | `HYBRID_MERGE` (`weighted` / `rrf`) · `RRF_K` | `weighted` · `60` |
| การ rerank | `RERANK_MODE` (`auto` / `always` / `never`) · `DIVERSITY_MAX_PER_DOC` | `auto` · `0` |
| ตัวอ่าน PDF | `PDF_PARSER` · `PDF_FALLBACK` · `PDF_PARSER_FOR_SCAN` | `pymupdf` · `pymupdf` · `pymupdf` |
| OCR | `OCR_ENGINE` (`none` / `typhoon` / `tesseract`) · `OCR_MIN_TEXT_RATIO` | `none` · `0.2` |
| parse cache | `PARSE_CACHE` | `true` |

path พื้นฐาน (`BASE_DIR`, `DATA_DIR`, `STORAGE_DIR`, `INDEX_NAME`) คำนวณใน `src/bookmind/config.py` — `BASE_DIR` มาจาก `platform.paths.home()` (env `BOOKMIND_HOME` → โฟลเดอร์ที่มี `pyproject.toml` → โฟลเดอร์ของแพ็กเกจ) ไม่ได้ปรับผ่าน UI

### 3) ค่าของ LLM / provider — `src/bookmind/providers/`

ไม่ได้อยู่ใน `src/bookmind/config.py`: provider แต่ละตัวอ่าน env ของตัวเองตอนสร้าง client และคีย์อ่านจาก
`<PROVIDER_ID>_API_KEYS` (คั่นด้วย `,` เพื่อ round-robin) หรือบันทึกผ่าน Settings → ผู้ให้บริการ (เก็บใน SQLite)
ดูที่ `src/bookmind/providers/registry.py`

### คำแนะนำการปรับค่า

| Parameter | ปรับเมื่อ | คำแนะนำ |
|-----------|----------|---------|
| `CHUNK_SIZE` | ข้อมูลเป็นประโยคสั้นๆ เยอะ | ลดเป็น 300 |
| `CHUNK_SIZE` | ข้อมูลเป็นบทความยาว | เพิ่มเป็น 800 |
| `CHUNK_OVERLAP` | ค้นเจอข้อมูล "ครึ่งๆ กลางๆ" | เพิ่มเป็น 150 |
| `HYBRID_BM25_WEIGHT` | ค้นชื่อเฉพาะไม่ค่อยเจอ | เพิ่มเป็น 0.4 |
| `RERANK_SCORE_GAP` | อยากให้ rerank บ่อยขึ้น | ลดเป็น 0.10 |
| `RERANK_SCORE_GAP` | อยากให้ skip บ่อยขึ้น | เพิ่มเป็น 0.20 |
| `TOP_K_RETRIEVAL` | อยากให้ Reranker มี pool มากขึ้น | เพิ่มเป็น 20 |
| `BATCH_SIZE` | VRAM ไม่พอตอน build | ลดเป็น 16 |

> เปลี่ยน `EMBEDDING_MODEL` แล้วต้อง rebuild index ทุกครั้ง — ระบบตรวจ layout ของ index และเตือน
> ไม่ปล่อยให้พังเงียบ (`src/bookmind/rag/index_meta.py`)

---

## 13. ทรัพยากรที่ใช้ (VRAM/RAM)

> ตัวเลขทั้งหมดในหัวข้อนี้วัดจากคู่โมเดลรุ่นก่อน (`intfloat/multilingual-e5-large` + `BAAI/bge-reranker-v2-m3`) บน RTX 4060 8 GB — คู่ค่าเริ่มต้นปัจจุบันคือ Qwen3 0.6B ซึ่งเล็กกว่า แต่ยังไม่ได้วัดซ้ำบนเครื่องนี้

### VRAM Budget (RTX 4060 — 8 GB)

| Component | VRAM | หมายเหตุ |
|-----------|------|---------|
| e5-large | ~2.2 GB | GPU (Embedding) |
| bge-reranker-v2-m3 | ~2.2 GB | GPU (Reranking) |
| Vector index (FAISS — รุ่นก่อน) | ~0.01 GB | GPU (Vector Search) |
| CUDA overhead | ~0.8 GB | GPU (Base) |
| **BM25** | **0 GB** | **CPU only!** |
| **รวม** | **~5.2 GB** | เหลือ ~2.8 GB |

### RAM Usage

| Component | RAM |
|-----------|-----|
| BM25 index | ~50 MB |
| Text data (docs json + keyword pkl) | ~5 MB |
| Python + libs | ~500 MB |
| **รวม** | **~555 MB** |

### Storage

| ไฟล์ | เก็บอะไร |
|------|----------|
| `storage/qdrant/` | เวกเตอร์ + payload (Qdrant local mode) |
| `RAG_system.store.json` | ชื่อ collection ที่ index นี้อยู่ (ชื่อมีโมเดล+มิติ) |
| `RAG_system_docs.json` | chunk id → เอกสาร |
| `RAG_system_keyword.pkl` | สถานะ BM25 |
| `RAG_system_meta.json` | โมเดล/ค่าตั้งที่สร้าง index |

ขนาดขึ้นกับจำนวน chunk และโมเดล — ตัวเลข ~30 MB ของ `.faiss` ในตารางเดิมเป็นของคู่โมเดลรุ่นก่อน

---

## 14. ข้อมูลโมเดล AI

### Embedding: `Qwen/Qwen3-Embedding-0.6B` (ค่าเริ่มต้น)

- **มาจากไหน:** Hugging Face id ตาม `EMBEDDING_MODEL` — เก็บใน `~/.cache/huggingface/hub/models--Qwen--Qwen3-Embedding-0.6B`
- **เครื่องนี้:** แคช Hugging Face มีแต่ config/tokenizer (~4 MB) ยังไม่มีน้ำหนักโมเดล — ตัวเลขขนาด/VRAM ใน §13 เป็นของคู่โมเดลรุ่นก่อน
- **ติดตั้งแบบ offline:** ตั้ง `RAG_MODELS_DIR` ชี้โฟลเดอร์ที่มีโมเดล (ชื่อโฟลเดอร์ `org-name` หรือ `name`) — `config.resolve_model_path()` เลือกให้เอง
- **Prefix:** `query:` / `passage:` ไม่ต้องพิมพ์เอง — `src/bookmind/rag/embedder.py` ใส่ตามตระกูลโมเดล (override ด้วย `EMBEDDING_QUERY_PROMPT` / `EMBEDDING_DOC_PROMPT`)
- **ความยาวข้อความ:** `EMBEDDING_MAX_SEQ_LENGTH` (ว่าง = ค่าของโมเดล)
- **เปลี่ยนโมเดล:** Settings → Embedding แล้ว rebuild index

### Reranker: `Qwen/Qwen3-Reranker-0.6B` (ค่าเริ่มต้น)

- **มาจากไหน:** `RERANKER_MODEL` — แคชเดียวกับ embedding
- **ชนิด output:** คะแนนเดียวต่อคู่ (query, passage) ยิ่งสูงยิ่งเกี่ยวข้อง
- **ความยาวสูงสุด:** `RERANKER_MAX_LENGTH` (512)
- **จะเรียกหรือไม่:** `RERANK_MODE` = `auto` (ข้ามเมื่อคะแนนนำชัด ตาม `RERANK_SCORE_GAP`) / `always` / `never`

> รุ่นก่อนใช้ `intfloat/multilingual-e5-large` + `BAAI/bge-reranker-v2-m3` และโหลดจาก
> `/home/mikedev/MyModels/Model-RAG/` ซึ่งไม่มีในเครื่องนี้แล้ว — ที่อยู่และตัวเลขของคู่นั้นเป็นประวัติ

---

## 15. Flow Chart — ภาพรวมทุกขั้นตอน

> แผนภาพนี้วาดตาม pipeline รุ่นก่อน (คลัง `.jsonl` → e5-large + HyDE) — อ่านเป็นภาพรวมของ flow ได้ แต่การอ่านไฟล์จริงตอนนี้ผ่าน `src/bookmind/ingest` (§2) และ Stage 0 (HyDE) ไม่มีแล้ว (§16)

### A. Index Building (ทำครั้งเดียว)

```
data/*.jsonl
    │
    ▼  อ่านไฟล์ + parse JSON
    │
Raw Documents (3,002 entries)
    │
    ▼  TextChunker (500 chars, overlap 100)
    │
Chunked Documents (5,738 chunks)
    │
    ├──────────────────┐
    ▼                  ▼
e5-large Encode     tokenize_thai()
    │                  │
    ▼                  ▼
FAISS Index         BM25 Corpus
(5,738 vectors)     (5,738 token lists)
    │                  │
    ▼                  ▼
.faiss file         _bm25.pkl file
    │
    ▼
_data.pkl file (original text)
```

### B. Full RAG Pipeline (ทุกครั้งที่ถาม)

```
User Query
    │
    ▼
┌──────────────────────────┐
│  Stage 0: HyDE Transform │
│  (Groq LLaMA 3.3 70B)   │
│  ~1.5s                   │
└────────────┬─────────────┘
             ▼
    ┌────────┴────────┐
    ▼                 ▼
Dense Search       BM25 Search
(FAISS + GPU)      (CPU)
~5ms               ~1ms
    │                 │
    ▼                 ▼
Normalize 0-1      Normalize 0-1
    │                 │
    └─────────┬───────┘
              ▼
    Weighted Merge (0.7 + 0.3)
              │
              ▼
    Top-10 Candidates
              │
              ▼
    Adaptive Reranking Decision
    ┌──────────────────────────┐
    │ gap > 0.15 → ⚡ Skip!   │
    │ gap ≤ 0.15 → 🔬 Rerank │
    └──────────────────────────┘
              │
              ▼
    Top-5 Final Results
              │
              ▼
┌──────────────────────────┐
│  Stage 3: LLM Generation │
│  (Gemini 2.5 Flash)      │
│  SSE Streaming → Web UI  │
│  ~5-8s                   │
└──────────────────────────┘
              │
              ▼
    🎯 Answer + Sources
    ⏱️ Total: ~7-10s (with HyDE + Gen)
```

---

## 16. HyDE — Query Transform

> **ไม่มีในโค้ดปัจจุบัน** — agent loop แทนที่ HyDE แล้ว (ดู `docs/agent_loop.md`)

### HyDE คืออะไร?

**HyDE (Hypothetical Document Embedding)** คือเทคนิคที่ใช้ LLM สร้าง "เอกสารสมมติ" จากคำถาม แล้วใช้เอกสารสมมตินั้นเป็นคำค้นแทนคำถามเดิม

> 🎓 **ที่มาทางวิชาการ:** HyDE ถูกนำเสนอในงานวิจัยของ Gao et al. (2023) จาก Carnegie Mellon University ชื่อว่า *"Precise Zero-Shot Dense Retrieval without Relevance Labels"* — แนวคิดหลักคือ LLM ไม่จำเป็นต้องเก่งเรื่องค้นหา แต่สามารถ "จินตนาการ" ว่าเอกสารที่ตอบคำถามควรมีหน้าตาแบบไหน เพื่อช่วยให้ embedding search ทำงานได้ดีขึ้น

### 🎓 Deep Dive: Vocabulary Mismatch Problem

ปัญหาหลักที่ HyDE แก้คือ **Vocabulary Mismatch** — ผู้ใช้กับผู้เขียนหนังสือใช้คำคนละชุด:

```
ผู้ใช้ถาม:         "วิธีตื่นเช้า"
เอกสารจริงเขียน:   "การปรับ circadian rhythm เพื่อพัฒนาคุณภาพการนอน"

Dense Search:      query vector vs doc vector → คะแนนต่ำ (คำต่างกัน)
BM25:              ไม่มีคำตรงกันเลย → คะแนน 0

HyDE สร้างเอกสารสมมติ:
"การตื่นเช้าอย่างมีประสิทธิภาพต้องเริ่มจากการปรับ circadian rhythm
ของร่างกาย โดยกำหนดเวลานอนให้สม่ำเสมอ หลีกเลี่ยงแสงสีฟ้า..."

→ เอกสารสมมตินี้มีคำศัพท์เหมือนเอกสารจริง!
→ Embedding ใกล้กัน → ค้นเจอ!
```

> 💡 **สรุปง่ายๆ:** HyDE ทำหน้าที่เป็น "นักแปล" ที่แปลงคำถามภาษาธรรมดา → เป็นภาษาเดียวกับเอกสาร

### ทำไมใช้ Groq แทน Gemini?

| ปัจจัย | Groq (LLaMA 3.3 70B) | Gemini 2.5 Flash |
|--------|----------------------|------------------|
| **ความเร็ว** | ~1.5s (เร็วมาก) | ~3-5s |
| **ค่าใช้จ่าย** | ฟรี (tier) | ฟรี (tier) |
| **หน้าที่** | สร้างเอกสารสมมติ (ไม่ต้องแม่นมาก) | สร้างคำตอบสุดท้าย (ต้องแม่น) |
| **Rate Limit** | แยก pool (3 keys) | แยก pool (10 keys) |

**เหตุผลหลัก:** แยก LLM ออกเป็น 2 ตัวเพื่อ:
1. **ความเร็ว:** Groq เร็วกว่า Gemini 2-3 เท่าสำหรับงาน HyDE
2. **Rate Limit:** ไม่แย่ง quota กับ Gemini ที่ต้องใช้สร้างคำตอบ
3. **Separation of Concerns:** แต่ละ LLM ทำหน้าที่เดียว

### ไฟล์: `core/query_transformer.py`

| Component | รายละเอียด |
|-----------|----------|
| LLM | Groq LLaMA 3.3 70B |
| Prompt | Concept-driven, เขียนเหมือนผู้เขียนหนังสือ |
| Max Tokens | 512 |
| Temperature | 0.7 (สร้างสรรค์เล็กน้อย) |
| Fallback | ถ้า API ล่ม → ใช้ query เดิม |
| เปิด/ปิด | `config.ENABLE_HYDE = True/False` |

### Flow

```
"วิธีสร้างนิสัยที่ดี"
    │
    ▼ (Groq LLaMA 3.3 70B)
    │
"การสร้างนิสัยที่ดีต้องเริ่มจากการเข้าใจกลไกของนิสัย
ซึ่งประกอบด้วย 4 ขั้นตอน: สัญญาณกระตุ้น (Cue),
แรงปรารถนา (Craving), การตอบสนอง (Response),
และรางวัล (Reward)..."
    │
    ▼ (ใช้เป็นคำค้นแทน)
    │
Hybrid Search → Adaptive Reranking → Results
```

---

## 17. Multi-Provider LLM Generation — Gemini, Ollama, Groq

> **ของรุ่นก่อน** — ปัจจุบัน provider อยู่ใน `src/bookmind/providers/` (registry + manager + client ต่อ api_format) และ tool/prompt อยู่ใน `src/bookmind/agent/` — ดู `docs/agent_loop.md`

### หน้าที่

รับผลลัพธ์จาก Search + Reranking แล้วสร้างคำตอบให้ผู้ใช้ พร้อมอ้างอิงแหล่งที่มา

> 🎓 **Grounding คืออะไร?** ในบริบท AI, Grounding หมายถึงการทำให้ LLM "ยึดโยง" คำตอบกับข้อมูลจริง แทนที่จะตอบจากความรู้ทั่วไป (ซึ่งอาจผิด/เก่า) ระบบ RAG ทำ Grounding โดยการส่ง context จากหนังสือจริงให้ Gemini อ่านก่อนตอบ → คำตอบจึงอ้างอิงได้ ไม่หลอน

### ไฟล์: `src/bookmind/providers/generator.py` และ `src/bookmind/providers/gemini_provider.py`

| Component | รายละเอียด |
|-----------|----------|
| **Gemini (Google)** | โมเดลหลักสำหรับการตอบคำถามทั่วไป (Fast & Accurate) |
| **Ollama (Local)** | สำหรับรันโมเดลในเครื่อง (เช่น qwen, llama) เพื่อความปลอดภัยสูงสุด |
| **Groq (Llama)** | สำหรับงานที่ต้องการ Low-latency สูงสุด เช่น HyDE |
| Temperature | 0.3 (สำหรับการตอบคำถาม) / 0.7 (สำหรับการทำ HyDE) |
| Prompt | โหลดจาก `core/prompts/*.txt` ผ่าน Prompt Registry |
| Key Rotation | จัดการ API Keys แบบ Round-robin อัตโนมัติ |

### 💡 Token Efficiency & Conciseness (v3.5)
เราปรับจูนการสร้างคำตอบให้ประหยัดโทเค็นและรวดเร็วขึ้น:
1. **Adaptive Conciseness**: ถ้าคำถามง่าย AI จะตอบสั้นทันที (1-3 ประโยค) โดยไม่ทวนคำถาม
2. **No Fluff Policy**: ตัดคำเกริ่นและคำเชื่อมที่ฟุ่มเฟือยออกทั้งหมด
3. **Token Capping**: กำหนดเพดานความยาวคำตอบให้เหมาะสมกับระดับความซับซ้อนของคำถาม

### 🎓 Deep Dive: Temperature คืออะไร?

Temperature ควบคุม "ความสุ่ม" ของการเลือกคำถัดไปของ LLM:

```
Temperature = 0.0 → เลือกคำที่น่าจะเป็นมากที่สุดเสมอ (deterministic)
Temperature = 0.3 → เลือกคำที่ดีที่สุด แต่มีความหลากหลายเล็กน้อย ← ค่าที่เราใช้
Temperature = 0.7 → สร้างสรรค์ขึ้น (HyDE ใช้ค่านี้)
Temperature = 1.0 → สุ่มมาก คำตอบอาจไม่ตรงประเด็น
```

**ทำไมใช้ 0.3?** เพราะงาน RAG ต้องการคำตอบที่ **ถูกต้อง ตรงตามเอกสาร** — ถ้าสุ่มมาก LLM อาจ "แต่งเรื่อง" แทนที่จะยึดตาม context ที่ให้มา

### 🎓 Deep Dive: ทำไมใช้ Streaming?

```
แบบไม่ Streaming (รอจนเสร็จ):
  ผู้ใช้ถาม → [......รอ 8 วินาที......] → คำตอบทั้งหมดปรากฏ
  ❌ ผู้ใช้รู้สึกว่าระบบค้าง

แบบ Streaming (ทีละ token):
  ผู้ใช้ถาม → [ก] [กา] [การ] [การส] [การสร้] [การสร้าง]...
  ✅ ผู้ใช้เห็นคำตอบทันทีใน 0.5 วินาที
  ✅ สามารถอ่านไปพร้อมกับที่ AI สร้างข้อความ
```

> 💡 **UX Insight:** งานวิจัยด้าน UX พบว่าผู้ใช้รู้สึกว่าระบบเร็วขึ้นถึง **3-5 เท่า** เมื่อใช้ streaming แม้เวลาจริงจะเท่ากัน — เพราะสมองมนุษย์ "ไม่ชอบรอ" แต่ "ยอมรับความช้า" ถ้าเห็นว่ามี progress

### System Prompt Design

Prompt ถูกออกแบบให้ AI **วิเคราะห์คำถามก่อน** แล้วเลือกบทบาทที่เหมาะสม:

```
คำถามเรียบง่าย → ตอบสั้นตรงประเด็น
คำถามซับซ้อน → ใช้โครงสร้าง (ขั้นตอน, กรอบวิเคราะห์)
การวิเคราะห์ → ทำหน้าที่เป็นนักวิเคราะห์
การวางแผน → ทำหน้าที่เป็นนักวางแผน
คำถามทั่วไป → ทำหน้าที่เป็นที่ปรึกษา
```

> 🎓 **Prompt Engineering Tip:** การให้ AI "วิเคราะห์คำถามก่อนในใจ" (chain-of-thought) แล้วค่อยเลือกรูปแบบคำตอบ ช่วยให้คำตอบมีคุณภาพสูงกว่าการสั่งให้ตอบรูปแบบเดียวทุกครั้ง เพราะคำถามแต่ละแบบต้องการรูปแบบคำตอบที่แตกต่างกัน

### Pipeline ใน generate()

```
query + search_results
    │
    ▼ _build_context()
    │ → จัดรูปแบบ [แหล่งที่ 1] (ความเกี่ยวข้อง: 0.95)...
    │
    ▼ _build_prompt()
    │ → รวม query + context → prompt
    │
    ▼ Gemini API (stream=True)
    │ → yield chunks ทีละ token
    │
    ▼ SSE → Frontend
```

---

## 18. Core Package — API Keys & Modules

> **ของรุ่นก่อน** — โฟลเดอร์ `core/` ถูกยุบเข้า `src/bookmind/` แล้ว (providers · platform · ingest · rag · agent) แผนที่จริงอยู่ที่ [architecture.md](architecture.md) — ส่วน Key Manager ยังอยู่ที่ `src/bookmind/platform/key_manager.py`

โฟลเดอร์ `core/` เก็บ modules ที่เกี่ยวกับ LLM, API keys, และ secrets

> 🎓 **ทำไมต้องแยกเป็น package?** เพราะหลักการ **Separation of Concerns (SoC)** — โค้ดที่จัดการ API keys และ LLM มีหน้าที่ต่างจากโค้ดที่ทำ RAG (search, chunk, embed) การแยกไว้ทำให้เปลี่ยน LLM หรือเพิ่ม key ได้โดยไม่กระทบส่วนอื่น

### โครงสร้างใหม่ (Modular)

```
core/
├── retrieval/          🔍 Modular Retrieval Pipeline (tokenizer/base_search/keyword/reranker/pipeline)
├── agent/              🔁 Agent loop (loop/guards/spill/prompts/runner/tools)
├── llm/                🤖 LLM Multi-Provider Architecture
│   ├── registry.py     ทะเบียน provider + ชื่อ env ของคีย์ (<PROVIDER_ID>_API_KEYS)
│   ├── manager.py      ✨ หัวใจหลักในการสลับ Provider และโมเดล
│   ├── shared/         Types, HTTP client, tool stream, prompt cache
│   └── openai_chat/ · openai_responses/ · anthropic_messages/ · llamacpp/ · ollama/
├── prompts/            📜 personas.json
├── database.py         💾 SQLite (settings, docs, chats, providers)
├── ingestor.py         📥 อัปโหลด/ลบเอกสาร
├── library.py          📂 data/uploads · data/tmp
├── document_loader.py  📄 Multi-format File Loader
└── key_manager.py      🔑 Round-robin API key rotation
```

### Config แยก 2 ระดับ (Separation of Concerns)

| ไฟล์ | หน้าที่ | ตัวอย่าง |
|------|--------|--------|
| `config.py` (root) | RAG tuning parameters | CHUNK_SIZE, HYBRID_WEIGHT, RERANK_GAP |
| `src/bookmind/providers/registry.py` | ทะเบียน provider + ชื่อ env ของคีย์ | `<PROVIDER_ID>_API_KEYS`, `SITE_URL`, `SITE_NAME` (header ของ OpenRouter) |
| `src/bookmind/providers/llamacpp/config.py`, `src/bookmind/providers/ollama/config.py` | ค่าตั้งของแต่ละ provider จาก env | `LLAMACPP_TEMPERATURE`, `LLAMACPP_TIMEOUT`, `OLLAMA_NUM_CTX` |

> 🎓 **Singleton Pattern คืออะไร?** `src/bookmind/providers/registry.py` ถือ `registry = ProviderRegistry()` ไว้ตัวเดียวในโปรเซส โมดูลที่ต้องการ provider จึงใช้ตัวเดียวกันทั้งหมดโดยไม่ต้องอ่านค่าใหม่ทุกจุด ส่วน `config.py` อ่านค่าตั้งผ่าน `__getattr__` ทุกครั้งที่เข้าถึง (DB → env → default) จึงไม่ต้อง restart เมื่อเปลี่ยนค่าใน Settings

### Key Manager — Round-Robin Rotation

```
Key Pool: [K1, K2, K3, K4, K5, K6, K7, K8, K9, K10]
                                                 │
Request 1 → K1                                   │
Request 2 → K2                                   │
Request 3 → K3 ... → Request 10 → K10 → K1 (วนซ้ำ)
```

### 🎓 Deep Dive: Rate Limiting คืออะไร?

**Rate Limiting** คือการที่ผู้ให้บริการ API จำกัดจำนวน request ต่อช่วงเวลา:

```
1 Gemini API Key = ~15 requests/นาที

ถ้ามี 1 key:   15 req/min → หมดเร็วมากถ้ามีหลายคนใช้
ถ้ามี 10 keys: 150 req/min → รองรับได้สบาย

วิธีแก้: Round-Robin กระจาย request ไปทุก key เท่าๆ กัน
```

> 💡 **เทียบกับ Tier ผู้ให้บริการ:** บริษัทใหญ่อย่าง Google, OpenAI ใช้ Rate Limit เพื่อป้องกันการใช้งานเกินโควต้า (โดยเฉพาะ API tier ฟรี) การใช้หลาย key หมุนเวียนคือวิธีที่นิยมใช้ในโปรเจคระดับเรียนรู้และ prototype

---

## 19. Web UI — FastAPI + SSE

### ไฟล์: `bookmind serve`, `src/bookmind/api/routes/`, และ `src/bookmind/api/sse_handlers.py`

Web UI ถูกแยกเป็นสัดส่วนโดยใช้ FastAPI Routers เพื่อแยกหน้าที่ของ Chat และ Admin ออกจากกัน พร้อมระบบ SSE ที่เป็นอิสระ:

### 🎓 Deep Dive: SSE vs WebSocket

| คุณสมบัติ | SSE (ที่เราใช้) | WebSocket |
|-----------|------------|----------|
| **ทิศทาง** | Server → Client (stream) | 2 ทาง |
| **Protocol** | HTTP ธรรมดา | Protocol แยก |
| **ความซับซ้อน** | น้อยมาก | ซับซ้อนกว่า |
| **Retry** | มี auto-reconnect | ต้องเขียนเอง |
| **เหมาะกับ** | Streaming ทางเดียว (เช่น AI chat) | Realtime 2 ทาง (เช่น game, chat) |

**ทำไมเลือก SSE?** เพราะระบบ RAG ต้องการแค่ **server ส่งข้อมูลไป client** (ทางเดียว) — SSE ทำได้ง่ายกว่า WebSocket และทำงานบน HTTP ธรรมดา ไม่ต้องจัดการ connection พิเศษ

> 💡 ChatGPT, Claude, Gemini ล้วนใช้ SSE สำหรับการ stream คำตอบทั้งหมด

### 🎓 Deep Dive: Async Architecture

งานที่บล็อก event loop ถูกย้ายไป thread ด้วย `asyncio.to_thread()` — อยู่ใน `src/bookmind/api/routes/chat.py` (`library.purge_temp`), `src/bookmind/api/routes/admin.py` (`creator.remove_document`) และ `src/bookmind/ingest/ingestor.py` (ingest/ลบเอกสาร + reload searcher) ส่วน `bookmind serve` เองมีแค่ mount router และ static:

```
ปัญหา:
- RAG Search ใช้ GPU + คำนวณหนัก (งาน CPU-bound)
- FastAPI เป็น async (งาน I/O-bound)
- ถ้าเรียก search ตรงๆ → server จะค้าง (รับ request อื่นไม่ได้)

วิธีแก้:
- asyncio.to_thread(fn) → ย้ายงานหนัก (ingest, ลบเอกสาร, purge ไฟล์ชั่วคราว) ไป thread แยก
- ฝั่งแชต: `src/bookmind/api/chat_service.py` รัน `src/bookmind/agent/runner.run_agent` (generator แบบ sync) ใน worker thread แล้ว relay event ผ่าน queue
- event loop ยังว่างรับ request อื่นได้
```

### Technical Stack

| ชั้น | ใช้อะไร |
|------|---------|
| Frontend | Vanilla HTML/CSS/JS |
| Markdown | marked.js |
| Design | Dark + light theme + glassmorphism + Inter font |

### 🎨 Premium UI Layout (v4.1 Enhancements)
หน้าตาของระบบถูกยกระดับสู่มาตรฐาน **Gemini Design Language**:
1. **Sidebar Rail & Panel**: แยกส่วนของเมนูหลัก (Icon-only) และส่วนขยายเนื้อหา (เช่น ประวัติการแชท) เพื่อเพิ่มพื้นที่ใช้งานสูงสุด
2. **Harmonized Admin & Settings Panel**: หน้าจัดการข้อมูลและการตั้งค่าถูกปรับจูนให้เป็นธีมเดียวกัน ดึงสไตล์แยกเป็น `settings.css` มีการนำทางแบบแนวนอน (Horizontal Navigation) พร้อมตัวเลือกผู้ให้บริการ/โมเดล และเครื่องมือของ Agent
3. **RAG Visualization**: ในหน้าการตั้งค่ามีการแสดงแผนภาพการทำงานของระบบและคำนวณสัดส่วนน้ำหนักแบบ Dynamic อัตโนมัติ
4. **Glassmorphism & Micro-animations**: ใช้เอฟเฟกต์โปร่งแสงและแอนิเมชันขนาดเล็กในการเปลี่ยนผ่านหน้าจอ เพื่อความพรีเมียมและลื่นไหล
5. **Responsive Flexbox**: เลย์เอาต์ที่ยืดหยุ่น รองรับการย่อ/ขยายหน้าจอ และการใช้งานบนอุปกรณ์ต่างๆ ได้อย่างสมบูรณ์แบบ

> 🎓 **Glassmorphism คืออะไร?** เทรนด์การออกแบบ UI ที่ใช้พื้นหลังโปร่งใส (frosted glass) ผสม blur + ขอบโปร่งแสง ทำให้ UI ดูทันสมัยและสวยงาม ใน CSS ใช้ `backdrop-filter: blur()` + `background: rgba()` เพื่อสร้าง effect นี้

### SSE Event Types

| Event | Data | จังหวะ |
|-------|------|--------|
| `chat_id` | id ของบทสนทนา | ก่อนทุกอย่าง — client ใช้ต่อรอบถัดไป |
| `session_init` | persona ของรอบนั้น | เปิด session |
| `status` | `{stage, message}` | เริ่มงาน (`agent` = กำลังคิด) |
| `step_start` | เลข step | เริ่มรอบของ agent |
| `token` | `{text, step}` | ทุก token ที่โมเดลสร้าง |
| `reasoning` | ข้อความคิดของโมเดล (ถ้ามี) | ระหว่างคิด |
| `tool_call` | `{id, step, name, arguments}` | โมเดลขอเรียก tool |
| `tool_result` | `{id, step, name, error, duration}` | tool ตอบกลับ |
| `sources` | `{sources[], total}` | เมื่อมี passage ถูกอ้าง |
| `retry` | สาเหตุที่ลองใหม่ | error ชั่วคราว |
| `error` | `{message}` | จบด้วย error |
| `cancelled` | — | ผู้ใช้กดหยุด |
| `done` | `{finish, provider, model, total_time, sources_total, …}` | จบ turn |

รายชื่อ event มาจาก `src/bookmind/agent/runner.py` ตัวส่งคือ `src/bookmind/api/sse_handlers.py` — event ที่ไม่รู้จักไม่ถูกส่งต่อ

### API Endpoint

```
POST /api/ask
Body: {
  "query": "...",          // required
  "provider": "llamacpp",  // optional — เว้นได้ ใช้ค่าเริ่มต้นของผู้ให้บริการ
  "model": "...",          // optional
  "chat_id": "...",        // optional — ไม่ส่ง = เริ่มบทสนทนาใหม่
  "persona_id": "...",     // optional — ไม่ส่ง = persona จาก Settings
  "use_web_search": false, // optional — เปิด tool ค้นเว็บ
  "temp_file_path": "...", // optional — ไฟล์แนบจาก POST /api/chat/upload_temp
  "temp_file_name": "..."  // optional — ชื่อเดิมของไฟล์แนบ
}
Response: SSE stream (chat_id → session_init → status → step_start → token* → tool_call / tool_result → sources → done)
Legacy body fields `mode` และ `use_hyde` ยังรับได้แต่ถูกเมิน
```

### Frontend Features

- 🌙 Dark/light theme พร้อมปุ่มสลับบนแถบหัว
- 💬 Chat bubbles (ผู้ใช้ + โมเดล)
- 📑 Sources panel (คะแนน + เนื้อหา) เปิดจากปุ่มแหล่งอ้างอิง
- 🧠 Model picker + persona menu ใต้ช่องพิมพ์
- 🪙 ป้ายโทเคนสะสม · Cache hit % ของทั้งแชต
- 📱 แถบข้างย่อเป็น drawer บนจอแคบ

---

## 20. 🧠 Agentic RAG — Multi-hop Retrieval

> **ไม่มีในโค้ดปัจจุบัน** — ไฟล์ที่อ้าง (`core/query_decomposer.py`, `core/agent_memory.py`, `core/agentic_controller.py`) ไม่มีอยู่ในโปรเจกต์; agent loop ปัจจุบันอยู่ที่ `src/bookmind/agent/`

### Agentic RAG คืออะไร?

**Agentic RAG** คือการยกระดับ RAG ให้ AI ทำหน้าที่เหมือน **"นักวิจัย"** — ไม่ใช่แค่ค้นหาครั้งเดียวแล้วตอบ แต่สามารถ:

1. **วิเคราะห์คำถาม** → แยกเป็นคำถามย่อยที่ชัดเจน
2. **ค้นหาหลายรอบ** → แต่ละคำถามย่อยค้นแยกกัน
3. **ประเมินผล** → ข้อมูลที่ได้ครบหรือยัง?
4. **ค้นเพิ่ม** → ถ้ายังไม่ครบ สร้าง follow-up queries แล้วค้นอีก
5. **สังเคราะห์** → รวมข้อมูลจากทุกแหล่งสร้างคำตอบข้ามเล่ม

> 🎓 **ที่มาทางวิชาการ:** Agentic RAG เป็นแนวคิดจาก "AI Agents" — ระบบที่มีความสามารถในการวางแผน ใช้เครื่องมือ และตัดสินใจซ้ำ แทนที่จะทำงานแบบ single-shot ซึ่งเป็นข้อจำกัดหลักของ RAG ดั้งเดิม

### ทำไมต้อง Agentic?

| สถานการณ์ | Classic RAG | 🧠 Agentic RAG |
|-----------|-------------|----------------|
| "Atomic Habits สอนอะไร" | ✅ ค้นเจอเลย | ✅ bypass ไป classic |
| "เปรียบเทียบ Rich Dad กับ Psychology of Money" | ❌ ได้แค่เล่มเดียว | ✅ ค้นทั้ง 2 เล่ม + เปรียบเทียบ |
| "ใช้ Thinking Fast and Slow กับ Psychology of Money รอดจากวิกฤต" | ❌ ข้อมูลไม่ครบ | ✅ 3 sub-queries, 15 balanced chunks |

### 🎓 Deep Dive: Query Decomposition คืออะไร?

**Query Decomposition** คือกระบวนการแยกคำถามซับซ้อนเป็นคำถามย่อยที่ค้นหาได้ง่ายขึ้น:

```
คำถามเดิม: "เปรียบเทียบมุมมองเรื่องความสำเร็จระหว่าง Atomic Habits กับ 7 Habits"
                                    │
                                    ▼  QueryDecomposer (Groq LLM)
                        ┌───────────┴───────────┐
                        ▼                       ▼
            Sub-query 1:                Sub-query 2:
            "Atomic Habits              "7 Habits มุมมอง
             มุมมองเรื่อง                เรื่องความสำเร็จ
             ความสำเร็จ"                 และนิสัย"
```

LLM จำแนกคำถามเป็น 2 ประเภท:
- **simple:** คำถามเกี่ยวกับหนังสือเดียว/หัวข้อเดียว → bypass ไป Classic pipeline
- **complex:** คำถามเปรียบเทียบ/ข้ามเล่ม → เข้า Agentic loop

**ไฟล์:** `core/query_decomposer.py` — ใช้ Groq LLaMA 3.3 70B

### Architecture — 4 Core Modules

```
┌──────────────────────────────────────────────────────────┐
│                  AgenticController                        │
│               (Orchestrator หลัก)                         │
│                                                          │
│  ┌─────────────────┐    ┌───────────────────────┐        │
│  │ QueryDecomposer │    │     Evaluator         │        │
│  │ (Groq LLM)      │    │     (Groq LLM)       │        │
│  │ แตก sub-queries  │    │ ประเมิน sufficiency   │        │
│  └────────┬────────┘    └──────────┬────────────┘        │
│           │                        │                      │
│           ▼                        ▼                      │
│  ┌─────────────────────────────────────────────┐         │
│  │            AgentMemory                       │         │
│  │  • dedup chunks (fingerprint)                │         │
│  │  • track search history                      │         │
│  │  • balanced chunk selection (round-robin)     │         │
│  └─────────────────────────────────────────────┘         │
│                        │                                  │
│                        ▼                                  │
│              [RAGSearcher + HyDE]  ← ใช้เป็น "tool"       │
│              ไม่แก้โค้ดเดิมเลย                             │
└──────────────────────────────────────────────────────────┘
```

| Module | ไฟล์ | หน้าที่ |
|--------|------|--------|
| **QueryDecomposer** | `core/query_decomposer.py` | จำแนก simple/complex + แตก sub-queries |
| **Evaluator** | `core/evaluator.py` | ประเมินว่าข้อมูลครบหรือยัง + สร้าง follow-up |
| **AgentMemory** | `core/agent_memory.py` | Working memory + dedup + balanced selection |
| **AgenticController** | `core/agentic_controller.py` | Orchestrator ควบคุม loop ทั้งหมด |

> 🎓 **หลักการออกแบบ:** ระบบ Agentic ใช้หลัก **Separation of Concerns** — แต่ละ module มี interface ชัดเจน และ **ไม่แก้ไขโค้ดเดิม** (RAGSearcher, HyDE, LLM Generator) เลยแม้แต่บรรทัดเดียว RAGSearcher กลายเป็น "tool" ที่ Agent เรียกใช้

### 🎓 Deep Dive: Balanced Chunk Selection

ปัญหาสำคัญของ Multi-hop Search คือ **Source Imbalance** — เมื่อค้นจากหลายเล่ม ถ้าเรียง chunks ตาม score ทั้งหมด → chunks จากเล่มที่ score สูงกว่าจะ "ครอง" ที่ทั้งหมด:

```
ปัญหา (Global Top-K):
  Atomic Habits: 0.95, 0.93, 0.90, 0.88, 0.85  ← ได้หมด!
  7 Habits:      0.82, 0.80, 0.78, 0.76, 0.74  ← ไม่ได้เลย!
  
  Top-5 = [0.95, 0.93, 0.90, 0.88, 0.85]  ← จากเล่มเดียว!

แก้ไข (Balanced Round-Robin):
  Round 1: Atomic [0.95], 7 Habits [0.82]
  Round 2: Atomic [0.93], 7 Habits [0.80]
  Round 3: Atomic [0.90]
  
  Top-5 = [0.95, 0.82, 0.93, 0.80, 0.90]  ← จากทั้ง 2 เล่ม!
```

**วิธีการ:** `AgentMemory.get_balanced_chunks()` จัดกลุ่ม chunks ตาม `source_query` แล้ว round-robin เลือกสลับจากแต่ละกลุ่ม

**จำนวน chunks ที่ส่ง:** สำหรับ complex queries ระบบจะ scale ขึ้น: `TOP_K_DISPLAY × จำนวน sub-queries`

**ไฟล์:** `core/agent_memory.py` → `get_balanced_chunks()`

## 21. 🧠 Agentic RAG — Multi-hop Retrieval (Modular)

> **ไม่มีในโค้ดปัจจุบัน** — ไฟล์ที่อ้าง (`core/query_decomposer.py`, `core/agent_memory.py`, `core/agentic_controller.py`) ไม่มีอยู่ในโปรเจกต์; agent loop ปัจจุบันอยู่ที่ `src/bookmind/agent/`

ระบบ Agentic ถูกออกแบบใหม่เป็น **Modular Engine** เพื่อแยก Business Logic ออกจากการแสดงผล:

### โครงสร้างโมดูล (`core/agentic/`)

| โมดูล | หน้าที่ |
|-------|--------|
| `engine.py` | **Orchestration Logic:** ควบคุม Loop การทำงาน (Decompose -> Search -> Evaluate) |
| `formatter.py` | **UI Connector:** แปลงสถานะจาก Engine เป็นข้อความภาษาไทยและ SSE Events |
| `types.py` | **Data Schema:** นิยาม Data Classes (AgenticState, SubQuery) ที่ใช้ร่วมกัน |

### กระบวนการทำงาน (Multi-hop Loop)

1. **Decompose:** แตกคำถามซับซ้อนเป็นย่อยๆ
2. **Search Iteration:** วนค้นหาข้อมูลทีละส่วน และเก็บไว้ใน Memory
3. **Evaluate:** ประเมินความมั่นใจ (Confidence Score)
   - ถ้าคะแนน ≥ Threshold → จบการค้นหา
   - ถ้าคะแนน < Threshold → สร้างคำถามเพิ่ม (Follow-up) แล้ววนใหม่

### Pipeline Flow แบบเต็ม (Modular)

```mermaid
sequenceDiagram
    participant S as ChatService
    participant E as AgenticEngine
    participant F as AgenticFormatter
    participant M as AgentMemory
    
    S->>E: run_agentic_loop(query)
    E->>E: Decompose Query
    E-->>F: update_state(decomposed)
    F-->>S: emit(agentic_decompose)
    
    loop Every Iteration
        E->>E: Search Sub-queries
        E->>M: Save Chunks
        E-->>F: update_state(search_done)
        F-->>S: emit(agentic_search)
        
        E->>E: Evaluate Sufficiency
        E-->>F: update_state(eval_result)
        F-->>S: emit(agentic_evaluate)
    end
    
    E->>S: Final Memory Results
```

### Configuration — การปรับค่า Agentic

| Parameter | ค่า | ปรับเมื่อ |
|-----------|-----|----------|
| `AGENTIC_MAX_ITERATIONS` | 3 | เพิ่มถ้าอยากให้ค้นลึกขึ้น |
| `AGENTIC_SUFFICIENCY_THRESHOLD` | 0.7 | ลดถ้าอยากให้ค้นเพิ่มบ่อยขึ้น |
| `AGENTIC_MAX_CHUNKS` | 20 | เพิ่มถ้ามี context window เหลือเยอะ |

---

## 22. 🎭 Persona Management System

ระบบที่ช่วยให้ผู้ใช้สามารถสลับ "บทบาท" หรือ "บุคลิก" ของ AI ได้ตามต้องการ เพื่อให้ได้คำตอบที่ตรงกับสายงานหรือมุมมองที่ต้องการ

### คุณสมบัติหลัก
- **Data-Driven:** โหลดบทบาททั้งหมดจากไฟล์ `personas.json` ทำให้เพิ่ม/แก้ไขบทบาทได้ง่ายโดยไม่ต้องแก้โค้ด
- **Tone & Style Control:** กำหนดหางเสียง (เช่น "ครับ"), ระดับความเป็นทางการ, และสไตล์การอธิบายได้
- **Model Config Override:** แต่ละบทบาทสามารถกำหนด `temperature` และโมเดลที่ต้องการใช้แยกกันได้ เพื่อผลลัพธ์ที่เหมาะสมที่สุด
- **Global Rules:** บังคับใช้กฎกลาง (เช่น การลงท้ายด้วย "ครับ" เสมอ) เพื่อความสุภาพและเป็นมาตรฐานเดียวกัน

---

## 23. 🌐 Web Search (DuckDuckGo)

ระบบค้นหาข้อมูลผ่านอินเทอร์เน็ตแบบ Real-time เพื่อลดปัญหาการหลอน (Hallucination) หรือตอบคำถามที่ข้อมูลใน RAG ไม่ครอบคลุม (เช่น ข่าวสารปัจจุบัน, ข้อมูลล่าสุด)

### โครงสร้างการทำงาน
- **Library:** ใช้ `duckduckgo-search` (`ddgs`) ซึ่งเป็นไลบรารีที่ไม่ต้องใช้ API Key และติดตั้งได้ง่าย
- **Multi-backend Fallback:** เพิ่มระบบสลับช่องทางการเชื่อมต่ออัตโนมัติ (html, lite) หาก duckduckgo หลัก (api) ขัดข้อง เพื่อรักษาความเสถียร (Resilience)
- **Web Search HyDE & Query Sanitization:** มีการทำความสะอาดและวิเคราะห์คำถามแบบ HyDE ก่อนส่งไปค้นหาหน้าเว็บจริง ช่วยให้คีย์เวิร์ดแม่นยำขึ้นสำหรับภาษาไทย
- **Pipeline:** ถูกออกแบบมาเป็นแบบ **Exclusive** (อ่านเพิ่มเติมที่ส่วน 23)
- **Agentic Integration:** ในโหมด Agentic RAG ระบบสามารถดึง Web Search มาใช้ใน sub-queries แต่ละขั้นตอนได้ หากเปิดโหมด Web

---

## 24. 📄 File Upload — ไฟล์แนบในแชต

ระบบรองรับการอัปโหลดไฟล์ผ่าน Web UI แบบชั่วคราว (Session-based) เพื่อให้ผู้ใช้ "พูดคุย" กับไฟล์เฉพาะกิจโดยไม่ต้อง Ingest เข้าสู่คลังหลัก

### โครงสร้างการทำงาน
- **Temp File Storage:** ไฟล์ถูกเก็บชั่วคราวใต้ `data/tmp/` แล้วลบเมื่อจบเซสชัน
- **Pipeline Bypass:** ไฟล์แนบไม่ถูกค้นด้วย Qdrant/BM25 — โมเดลอ่านเนื้อหาผ่าน tool `read_attachment`
- **Persistence:** ไฟล์แนบจะคงอยู่ใน Context ของ UI จนกว่าผู้ใช้จะกดกากบาท (Remove File) ทำให้สามารถถามคำถามต่อเนื่องเกี่ยวกับไฟล์นั้นได้

---

## 25. 🔀 Mutually Exclusive Pipeline (Architecture)

> **ของรุ่นก่อน** — ตอนนี้ web search และไฟล์แนบเป็น tool ในลูปเดียว (`web_search`, `read_attachment`) ไม่ใช่ท่อแยกกัน — ดู [agent_loop.md](agent_loop.md)

สถาปัตยกรรมของ BookMind v4.1 ถูกออกแบบด้วยหลักการ **Single Responsibility Principle (SRP)** และ **Separation of Concerns (SoC)** ทำให้การไหลของข้อมูล (Data Flow) เดินเป็นท่อทางเดียวที่ชัดเจน ไม่มี Technical Debt หรือ Spaghetti Code

### องค์ประกอบของท่อข้อมูล
ระบบใช้โครงสร้าง `if / elif / else` ในการเลือกแหล่งที่มาของข้อมูลเพียงแหล่งเดียว (Mutually Exclusive) เพื่อป้องกัน Context Contamination (การปนกันของข้อมูล):

1. **ท่อ Web Search (`if use_web_search:`):** 
   - ดึงข้อมูลจาก DuckDuckGo อย่างเดียว 
   - **ข้าม** การโหลดไฟล์และการค้นหา RAG ทั้งหมด
2. **ท่อ Upload File (`elif temp_file_path:`):** 
   - ดึงเนื้อหาจากไฟล์แนบ 
   - **ข้าม** การค้นหา RAG ทิ้ง
3. **ท่อ RAG ปกติ (`else:`):** 
   - หากไม่มีการเปิดเว็บหรืออัปโหลดไฟล์ ระบบจึงจะเข้าสู่ท่อ RAG (Dense + BM25 + Rerank)

การออกแบบนี้การันตีความโปร่งใสของข้อมูล ป้องกันไม่ให้ AI สับสนระหว่างข้อมูลภายในและข้อมูลจากภายนอก และเอื้อต่อการขยายสเกลในอนาคต (Scalability)

---

## 26. 🧠 Conversation Memory & Heuristic Fast-Path (v4.2)

> **ไม่มีในโค้ดปัจจุบัน** — ประวัติแชตเก็บใน SQLite และส่งเป็นข้อความใน transcript

ระบบจัดเก็บประวัติการสนทนาและสวมบริบทแบบ Multi-turn ถูกออกแบบโดยคำนึงถึง **Latency & Cost Optimization** เพื่อไม่ให้การใช้ RAG ยาวนานส่งผลเสียต่อเวลาตอบสนองและต้นทุนค่า Token ของผู้ใช้

### Heuristic Fast-Path Gateway (การคัดกรองอัจฉริยะ)

ในการคุยแบบสลับรอบ (Multi-turn) การเรียก LLM เพื่อปรับปรุงคำค้นหา (Query Contextualization) ในทุกๆ รอบ จะสร้างภาระด้านต้นทุนและเพิ่มเวลาตอบสนอง (Latency) ~300-500ms โดยไม่จำเป็นสำหรับคำถามที่เป็นเอกเทศ (Stateless Queries)

ระบบจึงนำเทคนิค **Heuristic Fast-Path Gateway** มาใช้ โดยกรองคำถามด้วย `CONTEXT_TRIGGERS` (0ms overhead) ก่อนที่จะตัดสินใจเรียกใช้ LLM:

```
คำถามล่าสุด
    │
    ├─► [ประวัติว่างเปล่า / Turn แรก] ───────────────► ⚡ Fast-Path (ข้าม LLM)
    │
    ├─► [ไม่มีคำระบุความสัมพันธ์ / สรรพนาม] ─────────► ⚡ Fast-Path (ข้าม LLM)
    │   (เช่น "เล่าปี่คือใคร?")
    │
    └─► [มีคำระบุความสัมพันธ์ / สรรพนาม] ────────────► 🔬 Contextualization Loop
        (เช่น "แล้ว อีกคนล่ะ", "เล่มแรก", "เขามีบทบาทอย่างไร")
```

### รายการคำคัดกรองบริบท (`CONTEXT_TRIGGERS`)
ประกอบด้วยคำสรรพนาม คำลักษณนาม คำชี้เฉพาะ และความสัมพันธ์ในภาษาไทยและภาษาอังกฤษ:
- **คำสรรพนามและชี้เฉพาะ:** `เขา`, `เธอ`, `มัน`, `นั้น`, `นี้`, `นู้น`, `ที่พูดถึง`, `แบบนั้น`, `ดังกล่าว`
- **ลักษณนามและลำดับเวลา:** `แรก`, `สุดท้าย`, `อีก`, `เล่ม`, `ข้อ`, `ตอน`, `เรื่อง`, `อัน`, `ไหน`, `ก่อน`, `หลัง`
- **ภาษาอังกฤษ:** `he`, `she`, `it`, `they`, `them`, `him`, `her`, `that`, `this`, `these`, `those`

### ผลดีด้านการจัดการหนี้ทางเทคนิค (Technical Debt Management)
- **ไม่ใช่หนี้ที่ซ่อนเร้น:** การใช้ Heuristic ร่วมกับ LLM ได้ถูกกำหนดให้อยู่ในสถาปัตยกรรมแบบเปิด เผยตัว และมีเอกสารนี้อ้างอิงชัดเจน (Intentional Architectural Trade-Off)
- **ปรับแต่งได้ง่าย:** หากรูปแบบภาษาของผู้ใช้เปลี่ยนแปลงไปในอนาคต นักพัฒนาเพียงแค่เข้ามาเพิ่มหรือลดคีย์เวิร์ดใน `CONTEXT_TRIGGERS` ภายใน `query_transformer.py` (ไฟล์นี้ไม่มีแล้ว) หรือจะย้ายไปเก็บใน Database เพื่อให้ Admin ปรับแก้ได้ทาง Settings ในอนาคต

---

> 📅 **Last Updated:** 9 ธ.ค. 2026
> 📝 **Author:** Antigravity AI (เนื้อหาเดิม v4.x) · หมายเหตุ v5/v6: Aetox
> 🔖 **Version:** 6.0 — เนื้อหาเดิม v4.2 + หมายเหตุ v5/v6 (โครง `src/bookmind/`, Qdrant)
