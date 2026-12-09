# 📚 BookMind

ระบบถามตอบจากหนังสือและเอกสารของคุณ ด้วย **agent ที่วนเรียกเครื่องมือเอง** (ค้นคลังหนังสือ · อ่านบริบท · ค้นเว็บ · อ่านหน้าเว็บ · อ่านไฟล์แนบ)
แทนที่จะค้นครั้งเดียวแล้วตอบ โมเดลจะค้น → อ่านผล → ค้นด้วยคำอื่น → ... จนมั่นใจ แล้วจึงตอบพร้อมเลขอ้างอิง `[n]`

**Developed by [Aetox.dev](https://aetox.dev)** · License: MIT

📘 [วิธีทำงานของ agent](docs/agent_loop.md) · 📘 [Technical Guide (บางส่วนเป็นของรุ่นก่อน — ดูหมายเหตุหัวไฟล์)](docs/technical_guide.md)

---

## สถาปัตยกรรม

```mermaid
graph TD
    UI[Web UI] <-- SSE --> API[FastAPI]
    API --> RUN[run_agent]
    RUN --> LOOP[Agent loop]
    LOOP <--> LLM[ชั้น LLM · core/llm]
    LOOP --> T1[search_books / read_book / list_books]
    LOOP --> T2[web_search / web_fetch]
    LOOP --> T3[read_attachment / read_output]
    T1 --> RAG[ชั้น RAG · core/retrieval]
    RAG --> EMB[Embedding]
    RAG --> BM[BM25]
    RAG --> RR[Reranker]
```

**ชั้น LLM กับชั้น RAG แยกกันเด็ดขาด** (ไม่ import กัน) agent เชื่อมสองฝั่งผ่าน tool เท่านั้น

### โมเดล 4 ช่อง — เปลี่ยนได้อิสระ ไม่ต้องแก้โค้ด

| ช่อง | ตั้งที่ | หมายเหตุ |
|---|---|---|
| **LLM** (ตัวตอบ) | หน้า `/providers` + Settings → ตัวตอบ | ค่าเริ่มต้น 3 เจ้า local ที่ไม่ต้องใช้คีย์: llama.cpp, Ollama, LM Studio — ค่ายภายนอก (OpenAI, Anthropic, Gemini, Groq, OpenRouter หรือ endpoint อื่นที่รับ OpenAI/Anthropic API) เพิ่มเองที่ `/providers` |
| **Embedding** | Settings → โมเดล RAG หรือ `EMBEDDING_MODEL` | ค่าเริ่มต้น `Qwen/Qwen3-Embedding-0.6B` · เปลี่ยนแล้วต้อง rebuild index (ระบบเตือนชัดเจน ไม่พังเงียบ) |
| **Reranker** | `RERANKER_MODEL` | ค่าเริ่มต้น `Qwen/Qwen3-Reranker-0.6B` |
| **BM25** (ตัวค้นคำ) | `keyword_retriever`, `bm25_variant`, `bm25_k1`, `bm25_b`, `keyword_tokenizer` | tokenizer ภาษาไทยเสียบเปลี่ยนได้ (`thai-newmm` / `char-ngram` / `simple`) |
| **ตัวอ่าน PDF** | `PDF_PARSER` (`pymupdf` / `docling` / `auto`) | ค่าเริ่มต้น `pymupdf` · `docling` ให้หัวข้อ/ตาราง/reading order ครบ (ติดตั้งเพิ่ม `pip install docling`) · ถ้าไม่ติดตั้งจะตกกลับ `pymupdf` พร้อมคำเตือน ไม่พัง |
| **OCR** | `OCR_ENGINE` (`none` / `typhoon` / `tesseract`) | ใช้เฉพาะหน้าที่มีข้อความน้อยมาก (ไฟล์สแกน) · `typhoon` คุยกับเซิร์ฟเวอร์ OpenAI-compatible ผ่าน `TYPHOON_OCR_BASE_URL` โมเดลไม่โหลดในโปรเซสนี้ |

เครื่อง VRAM 8 GB ใช้ Embedding/Reranker ขนาด 0.6B ได้สบาย; มี GPU ใหญ่กว่าก็เปลี่ยนเป็น 4B/8B โดยแก้แค่ชื่อโมเดล

ผลการอ่านไฟล์ถูก cache ต่อ (เนื้อไฟล์ + parser + ocr + เวอร์ชัน) ที่ `storage/parse_cache/` — สลับตัวอ่านหรือโมเดล OCR แล้วไม่ต้อง embed ใหม่ทั้งคลัง แค่ re-index เอกสารที่ต้องการ (`core/ingest/`, รายละเอียดใน `eval/README.md`)

---

## เริ่มใช้งาน

### 1. ติดตั้ง

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

### 2. เปิดตัวตอบ (LLM)

ค่าเริ่มต้นคือ llama.cpp (`llama-server`) — **ต้องเปิดด้วย `--jinja`** เพื่อให้เรียก tool ได้:

```bash
llama-server -m ~/models/<qwen-ขนาดเล็ก>.gguf --jinja -c 16384 --port 8080
```

พอร์ต 8080 เป็นของ llama-server ส่วนตัวเว็บ BookMind อยู่ที่ 8081 (`APP_PORT` ใน `config.py`)
ใช้ผู้ให้บริการอื่นแทน: เปิด `/providers` → เพิ่มปลายทาง (Base URL + รูปแบบ API + คีย์) แล้วเลือกโมเดลใน Settings

> ไฟล์ GGUF ต้องเข้ากับเวอร์ชัน llama.cpp ที่ใช้ (โมเดลสถาปัตยกรรมใหม่ต้องใช้ llama.cpp รุ่นใหม่พอ)

### 3. ใส่เอกสารแล้วรัน

```bash
python build_index.py          # สร้าง index จาก data/uploads (หรืออัปโหลดผ่านหน้า /admin — ใช้ได้แม้ยังไม่มี index)
python web_server.py           # http://localhost:8081
./run_all.sh                   # เว็บ + Discord bot (ถ้าตั้ง DISCORD_TOKEN)
```

- `data/uploads/` คือคลังหนังสือ: ทุกไฟล์ในนั้นถือเป็นหนังสือเมื่อสร้าง index ใหม่ และ `build_index.py` จะลงทะเบียนทุกเล่มในหน้า `/admin` ให้ด้วย
- การลบเอกสารที่หน้า `/admin` ลบครบทั้งสามที่: chunk ในดัชนี, ไฟล์ต้นฉบับ (ถ้าอยู่ใน `data/uploads/`) และแถวในฐานข้อมูล
- ไฟล์ที่แนบในแชตเก็บแยกที่ `data/tmp/` (ไม่ถูกทำ index และถูกล้างเมื่อเก่าเกิน 24 ชม.)

---

## เครื่องมือของ agent

| tool | ทำอะไร |
|---|---|
| `search_books` | ค้นคลัง (keyword + semantic + rerank) คืน passage พร้อมเลข `[n]` · กรองด้วย `doc` (ชื่อเล่ม) หรือ `category` ได้ |
| `read_book` | อ่าน passage รอบ ๆ ผลที่เจอ |
| `list_books` | รายชื่อเอกสารในคลัง (ชื่อ · หมวด · จำนวน passage) กรองด้วย `filter` |
| `book_outline` | สารบัญของเล่ม: ชื่อบท · หน้า · section id |
| `read_section` | อ่านทีละตอนตาม section id (~6 passage ต่อครั้ง) |
| `web_search` | ค้นเว็บ (`ddgs`, หลาย backend, กรองโดเมน, กัน rate limit) — เปิดด้วยปุ่มเว็บ |
| `web_fetch` | อ่านหน้าเว็บเป็น markdown + `find`, กัน SSRF — เปิดด้วยปุ่มเว็บ |
| `read_attachment` | อ่านไฟล์ที่แนบในแชต |
| `read_output` | อ่านต่อผลลัพธ์ tool ที่ยาวเกินจนถูกบันทึกลงไฟล์ (ส่ง `id` จากหมายเหตุท้ายผล + `offset`) |

Loop ไม่จำกัดรอบ (ตั้งเพดานได้ใน Settings → Agent) และมีกลไกกันวนซ้ำ/เว็บล่ม/ผลลัพธ์ล้น — รายละเอียดใน [docs/agent_loop.md](docs/agent_loop.md)

`book_outline` + `read_section` ทำงานได้เพราะตอนสร้าง index แต่ละ chunk จำได้ว่าอยู่ section ไหน (จาก heading ของ parser หรือ bookmark ของ PDF) — เอกสารที่ index ไว้ก่อนรุ่นนี้ยังค้นได้ปกติ แต่ `book_outline` จะว่างจนกว่าจะ re-index

---

## โครงสร้างโปรเจกต์

```
web_server.py     entry point ของเว็บ (FastAPI: mount router + static)
build_index.py    CLI สร้าง/rebuild index จาก data/uploads
discord_bot.py    บอท Discord (ส่งข้อความเข้า /api/ask ของเว็บ)
run_all.sh        รันเว็บ + Discord bot (ถ้าตั้ง DISCORD_TOKEN)
config.py         path ทั้งหมด (BASE_DIR คำนวณจาก __file__) + ค่าตั้ง RAG/retrieval
rag_creator.py    chunking + embedding + เขียน FAISS/BM25 index
rag_searcher.py   facade ของชั้น RAG (ใช้โดย tool ค้นหนังสือ)
core/              ingestor (อัปโหลด/ลบเอกสารลงดัชนี), database (SQLite), library (ที่เก็บ uploads/tmp),
                  document_loader, key_manager
core/ingest/      ตัวอ่านไฟล์ (parser slot: pymupdf / docling), OCR (typhoon / tesseract), parse cache
core/eval/        golden set + metrics (hit@k, doc_coverage, MRR)
core/agent/       agent loop, guards, spill, prompts, tools/, runner
core/llm/         registry ผู้ให้บริการ + manager + client (openai-chat / openai-responses / anthropic / llama.cpp / ollama)
core/retrieval/   embedder, reranker, BM25, tokenizer, index meta, pipeline
services/ api/    chat service, persona service, SSE, routes (chat, admin, providers, rag_models)
web/              หน้าเว็บ (แชต, settings, admin, providers) + web/static (css, js)
scripts/          เครื่องมือดูแลและวัดผล (rebuild, migrate, inspect, eval_retrieval, eval_sweep, eval_parsers)
eval/             ชุดคำถามมาตรฐาน (golden.jsonl) + README อธิบายตัวเลข
tests/            pytest (ไม่ต้องใช้โมเดลหรือเครือข่ายจริง)
```

## ทดสอบ

```bash
.venv/bin/python -m pytest tests -q          # เทสต์ระบบ (ไม่โหลดโมเดล)
.venv/bin/python scripts/eval_retrieval.py   # วัดคุณภาพ retrieval ด้วย eval/golden.jsonl (ต้องมี index ก่อน)
```

## เพิ่มผู้ให้บริการ LLM / โมเดลใหม่

- **ผู้ให้บริการใหม่**: `/providers` → เพิ่มปลายทางใหม่ (ไม่ต้องแก้โค้ด) หรือเพิ่ม 1 รายการใน `PRESETS` ของ `core/llm/registry.py`
- **Embedding/Reranker ใหม่**: เปลี่ยนชื่อโมเดล (ที่รองรับ sentence-transformers) หรือเขียน adapter 1 ตัวแล้วลงทะเบียนใน `core/retrieval/registry.py`

## อื่น ๆ

- Windows + Ollama ใน WSL: [docs/DEVELOPER_OLLAMA_FIX.md](docs/DEVELOPER_OLLAMA_FIX.md)
- ชุดคำถามทดสอบระบบ: [docs/ชุดคำถามจำลองเพื่อทดสอบระบบ.md](docs/ชุดคำถามจำลองเพื่อทดสอบระบบ.md)
