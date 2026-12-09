# หลักฐานว่า BookMind v6 ทำงานจริง (9 ธ.ค. 2026, 20:52)

ทุกบรรทัดด้านล่างคือผลที่เครื่องนี้พิมพ์ออกมาจริง ไม่ใช่คำอธิบาย — รันซ้ำได้ด้วยคำสั่งที่ให้ไว้
สภาพแวดล้อม: WSL Ubuntu, `.venv` ของโปรเจกต์, `BOOKMIND_HOME=/home/mikedev/BookMind` (ค่าที่ resolve เอง),
service รันด้วย `bookmind serve` ที่ `127.0.0.1:8081`, คลังมี 1 เอกสาร (`01-text.pdf`, 5 chunks)

## 1. เทสต์ทั้งชุด

```
$ .venv/bin/python -m pytest tests -q
331 passed, 1 skipped, 3 warnings in 138.91s (0:02:18)
```

1 ข้อที่ skip คือ `tests/test_eval_retrieval.py:141 — a real index exists here; this test needs an empty storage/`
เป็นเงื่อนไขเดิมของเทสต์ (ต้องมีคลังว่างถึงจะทดสอบเส้นทาง "ไม่มี index") — ก่อนอัปโหลดเอกสาร เทสต์นี้รันได้และผลคือ 332 passed
ทั้งสองกรณีไม่มีความล้มเหลว

> อัปเดต 9 ธ.ค. 2026 (หลังบันทึกนี้): suite เพิ่มเป็น 371 ข้อ — รันซ้ำบนเครื่องนี้ได้ `370 passed, 1 skipped` (ข้อที่ skip คือเงื่อนไขเดิมข้างบน)

## 2. service กับ index ที่สร้างจากหน้าเว็บ

```
$ curl -s http://127.0.0.1:8081/health
{"ok":true,"version":"6.0.0","store":"qdrant",
 "collection":"rag_system_qwen_qwen3_embedding_0_6b_1024","chunks":5,
 "embedder":"Qwen/Qwen3-Embedding-0.6B","index":true}

$ curl -s http://127.0.0.1:8081/v1/books
{"books":[{"title":"01-text","category":"General","chunks":5,"first_id":0,"doc_id":2}]}
```

index นี้เกิดจากอัปโหลด `data/samples/01-text.pdf` ผ่านหน้า `/admin` (ฟอร์มจริงของแอป) ไม่ใช่คำสั่งภายนอก
log ของ service: `[ingest] start document 2` → `[ingest] document 2 done (5 chunks)` → สถานะ `COMPLETED` บนตาราง

## 3. ค้นผ่าน HTTP (`/v1` — ทางที่เอเจนภายนอกใช้)

```
$ curl -s -X POST http://127.0.0.1:8081/v1/search \
    -H 'content-type: application/json' \
    -d '{"query":"การสร้างนิสัยเริ่มจากอะไร","k":2}'
{"hits":[{"text":"[General] [01-text]\nบทที่ 1 นิสัยเล็ก ๆ\nการสร้างนิสัยเริ่มจาก…
          "title":"01-text","doc_id":2,"score":1.0,"chunk_id":0,…}]}
```

## 4. MCP (เอเจนภายนอกที่พูด JSON-RPC)

ส่ง 4 ข้อความเข้า `bookmind mcp` ทาง stdio:

```
{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18"}}
{"jsonrpc":"2.0","id":2,"method":"tools/list"}
{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"search_books","arguments":{"query":"การสร้างนิสัย"}}}
{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"read_book","arguments":{"chunk_id":0}}}
```

คำตอบจริง (ตัดความยาว):

```
id1 → serverInfo {"name":"bookmind","version":"6.0.0"}, protocolVersion "2025-06-18"
id2 → tools: search_books · read_book · list_books · book_outline · read_section · ask_bookmind
id3 → isError=false · "พบ 3 passage … [chunk 0] 01-text · บทที่ 1 นิสัยเล็ก ๆ · p.1 · relevance 1.00"
id4 → isError=false · "[chunk 0] 01-text · บทที่ 1 นิสัยเล็ก ๆ · p.1 …"   ← ใช้ chunk_id ข้ามการเรียกได้
```

## 5. CLI บนคลังเดียวกับ service

```
$ bookmind doctor
โฟลเดอร์ข้อมูล: /home/mikedev/BookMind
✓ ฐานข้อมูล: /home/mikedev/BookMind/data/bookmind.db
✓    เอกสาร 1 รายการ · บทสนทนา 0 รายการ
✓ index: 5 chunks · embedder Qwen/Qwen3-Embedding-0.6B · keyword bm25 (thai-newmm)

$ bookmind books list
2	01-text [General]	5 passages
รวม 1 เอกสาร

$ bookmind books read 0 --before 0 --after 0
[0] 01-text · บทที่ 1 นิสัยเล็ก ๆ  ←
```

`books` หา service เจอที่ `127.0.0.1:8081` จึงอ่านผ่าน HTTP ไม่เปิด store เอง

## 6. กรณี service ถือ store อยู่ แล้วสั่ง index ตรง ๆ

```
$ bookmind index --force          # ขณะ bookmind serve เปิดอยู่
exit=1
โฟลเดอร์ index ถูกโปรเซสอื่นถืออยู่ (/home/mikedev/BookMind/storage/qdrant) — Qdrant local mode เปิดได้ทีละโปรเซส
ถ้า `bookmind serve` เปิดอยู่ ให้ใช้ `--via http://127.0.0.1:<พอร์ตของ serve>` หรือปิด service ก่อน
```

ไม่มี traceback และไม่มีอะไรถูกเขียนทับ · ทางที่ถูกคือ `bookmind index --via http://127.0.0.1:8081`
(ทดสอบแล้ว: service rebuild ให้และ reload searcher เอง)

## 7. ทั้งสแตก: ผู้ให้บริการ → ถาม → เอเจน → tool → คำตอบ

เพื่อพิสูจน์ว่าสายทั้งเส้นต่อกันครบ (ไม่ใช่แค่ชิ้นส่วนแยกกัน) ผมยก endpoint ที่พูดภาษา OpenAI Chat Completions
ขึ้นมาชั่วคราวที่ `127.0.0.1:8123` ลงทะเบียนเป็น provider `mock-test` ผ่าน API ของแอปเอง แล้วลบทิ้งหลังทดสอบ
**โมเดลเป็นตัวหลอก — ที่เหลือจริงทั้งหมด**: service จริง, `/v1/ask`, turn layer + approval gate, tool registry,
`search_books`, Qdrant, sources, SSE ของหน้าแชต

```
$ curl -X POST /api/providers/mock-test/test
{"ok":true,"message":"เชื่อมต่อสำเร็จ พบ 1 โมเดล (47 ms)","latency_ms":47,"model_count":1}

$ bookmind ask "การสร้างนิสัยเริ่มจากอะไร" --url http://127.0.0.1:8081 \
              --provider mock-test --model mock-answer --json
{
  "answer": "จาก passage ที่ค้นได้: \"[1] 01-text (relevance 1.00, chunk_id=0)\" — สรุปสั้น ๆ ตามข้อความนี้ [1]",
  "sources": [ {rank 1, title 01-text, score 1.00}, {rank 2, score 0.302}, {rank 3, score 0.292} ],
  "usage": {"prompt_tokens":120,"completion_tokens":40,"total_tokens":160,"cached_tokens":0},
  "steps": 2
}

log ของ endpoint (สองรอบ = ค้นแล้วตอบ):
[mock] asked the agent to search: 'การสร้างนิสัยเริ่มจากอะไร'
[mock] answered with the tool result in context
```

เส้น SSE ที่หน้าแชตใช้ (`POST /v1/ask` stream=true) เรียงเหตุการณ์ถูกต้องทั้งหมด:

```
event: chat_id · session_init · status · step_start · tool_call · tool_result
event: sources · step_start · token · token · done
```

`provider mock-test` ถูกลบออกหลังทดสอบ (`{"status":"deleted"}`) — ไม่ค้างในรายการผู้ให้บริการของ mike

## 8. บทสนทนายาว 6 รอบกับโมเดลจริง (Qwen3-4B Q4_K_M ผ่าน llama.cpp)

ขับผ่าน endpoint เดียวกับหน้าแชต (`POST /api/ask` + `chat_id` ต่อเนื่อง) ไม่มี mock ในเส้นนี้:

| รอบ | คำถาม | วินาที | ขั้น | tool | sources | ตัวอักษร | error |
|---|---|---|---|---|---|---|---|
| 1 | ในคลังมีหนังสืออะไรบ้าง | 259 | 2 | 1 | 0 | 90 | – |
| 2 | เล่มนั้นพูดถึงการสร้างนิสัยอย่างไร | 403 | 2 | 1 | **3** | 208 | – |
| 3 | เป้าหมายกับระบบต่างกันอย่างไร | 123 | 1 | 0 | 0 | 149 | – |
| 4 | สิ่งแวดล้อมมีผลกับนิสัยไหม | 272 | 1 | 0 | 0 | 250 | – |
| 5 | ยกข้อความจากเล่มมาหนึ่งประโยค | 165 | 1 | 0 | 0 | 139 | – |
| 6 | สรุปบทสนทนาทั้งหมดเป็นสองบรรทัด | 262 | 1 | 0 | 0 | 209 | – |

รวม 1,484 วินาที (24:44) · chat เดียว `a644ff73-53af-482d-b345-44b6490b5553` · เก็บครบ 12 ข้อความใน SQLite
หลังจบ `/health` ยัง `ok:true` และ service ไม่รีสตาร์ตระหว่างทาง

**สิ่งที่พิสูจน์ได้**: ทั้งเส้นรับบทสนทนายาวได้ ไม่แครช ไม่ค้าง ไม่มี event error; รอบ 2 คือ RAG เต็มรูปแบบ
(`search_books` → 3 passage → คำตอบมี `[1][3]`) และ prompt cache ทำงาน (prompt eval 31–89 tokens ต่อรอบ ไม่ใช่ 1.2k ทุกรอบ)

**สิ่งที่มันเปิดเผย (ยังไม่ได้แก้)**: ตั้งแต่รอบ 3 โมเดลเลือก **ไม่ค้น** แล้วตอบจากประวัติ แต่ยังอ้าง `[1]`
ซึ่งเป็น passage ของรอบก่อน — คำตอบจึงมีเลขอ้างอิงที่ไม่ได้มาจากการค้นของรอบนั้น (sources ว่างในรอบนั้น)
และความเร็ว 0.5–0.7 tok/s บน CPU ทำให้ผู้ใช้จริงรอ 2–7 นาทีต่อคำถาม

## 9. ข้อมูลเก่า/ใหม่ บน service ที่รันอยู่

ทดสอบสด (อัปโหลด → ค้น → ลบ → ค้น) ผ่าน API เดียวกับหน้าเว็บ และ `/v1` ที่เอเจนภายนอกใช้:

```
documents before: [(2, '01-text')]
upload: 200 · doc_id 3
ingest: COMPLETED · chunks: 1
search while it exists: [(5, 'Freshness Test', 1.0)]      ← เห็นทันที ไม่ต้องรีสตาร์ต service
read it: 200
delete: {'success': True, 'chunks_removed': 1, 'file_removed': True}
search after delete: [(2, '01-text'), (4, '01-text')]      ← ไม่คืนเอกสารที่ลบแล้ว
chunk 5 now: 404
health: chunks 5 · index true
```

กลไก: `src/bookmind/ingest/ingestor.py:30-35` (`_reload`) → `chat_service.reload_searcher()` (`api/chat_service.py:52-64`)
เรียกหลัง ingest/ลบทุกครั้ง และตั้ง searcher เป็น None เมื่อลบเล่มสุดท้าย

**ข้อจำกัดที่เหลือ** (ยังไม่ได้แก้):
- `chunk_id` ของเอกสารที่เหลือถูก **renumber** เมื่อมีการลบเล่มอื่น — id ที่ให้เอเจนภายนอกไปก่อนหน้าจะชี้คนละ passage หรือ 404
- คำตอบในบทสนทนาอ้าง `[n]` ของรอบก่อนได้ (เห็นในข้อ 8) — ถ้าเล่มถูกลบระหว่างบทสนทนา คำตอบจะอ้างสิ่งที่ไม่มีแล้ว
- `bookmind mcp --local` โหลด index ครั้งเดียวตอนเริ่ม: คลังเปลี่ยนระหว่างใช้งานจะเห็นของเก่าจนกว่าจะรีสตาร์ต (โหมดต่อ service ไม่มีปัญหานี้)
- เปลี่ยน embedding model แล้ว collection เก่ายังค้างใน `storage/qdrant` (ไม่ถูกอ่าน แต่ไม่มีคำสั่ง prune)

## 10. สิ่งที่ยัง **ไม่** ได้พิสูจน์

`bookmind ask` และช่องแชตยังไม่เคยตอบคำถามจริงบนเครื่องนี้ เพราะไม่มีผู้ให้บริการ LLM เปิดอยู่
(`which llama-server` ไม่เจอ, ไม่มี Ollama/LM Studio ตอบที่พอร์ตของมัน):

```
$ bookmind ask "how long is the boat" --url http://127.0.0.1:8081
exit=4
ผู้ให้บริการ LLM ใช้งานไม่ได้: ต่อ llama-server ไม่ได้ (http://127.0.0.1:8080): [Errno 111] Connection refused
```

เส้นทางคำตอบ (loop + tool + approval gate) ถูกพิสูจน์ด้วย fake provider ใน suite (`test_agent_loop`, `test_turn_approval`, `test_cli`)
แต่ **การตอบด้วยโมเดลจริงต้องเปิดผู้ให้บริการก่อน**: `llama-server -m <model>.gguf --jinja -p 8080` แล้วรันซ้ำ
