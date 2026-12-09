# Agent loop — วิธีที่ BookMind ตอบคำถาม

> **v6 (ธ.ค. 2026):** ลูปในเอกสารนี้ไม่เปลี่ยน · ที่เปลี่ยนคือพาธไฟล์ (ย้ายเข้า `src/bookmind/`) และมีชั้น `src/bookmind/turn/`
> ห่อลูปอีกชั้นเพื่อบังคับ approval ทุก tool call — อ่าน [architecture.md](architecture.md) ก่อน

BookMind ไม่ได้ "ค้นครั้งเดียวแล้วตอบ" อีกต่อไป โมเดลเป็นคนวนเรียกเครื่องมือ (tool) เองเป็นรอบ ๆ
แนวเดียวกับ OpenCode และ Aetox: **ค้น → อ่านผล → ค้นด้วยคำอื่น / อ่านบริบทรอบ passage / เปิดเว็บ → ... → ตอบ**
โมเดลเป็นคนตัดสินว่า "พอแล้ว" ด้วยการหยุดเรียก tool ไม่มีรอบตายตัว

```
user ──► run_agent() ──► AgentLoop ──┬─► LLM (src/bookmind/providers)      เรียก 1 ครั้งต่อ step แบบ stream
                                     └─► Tools ──► RAG (src/bookmind/rag) / เว็บ / ไฟล์แนบ
```

ชั้น **LLM** กับชั้น **RAG** แยกกันเด็ดขาด — ไม่ import กัน; มีแค่ agent ที่เชื่อมสองฝั่งผ่าน tool

## วงจรหนึ่ง step

```
while True:
    เรียกโมเดล 1 ครั้งพร้อมรายการ tool (stream)
    ถ้าโมเดลขอเรียก tool  → รันทุกตัว (ขนาน) → ต่อผลเข้า transcript → วนต่อ
    ถ้าไม่ขอ              → ข้อความที่ได้คือคำตอบ → จบ
```

เบรกมีเพียง: ยกเลิก (ปุ่ม Stop), repeat-wall, และ `max_steps` ถ้าผู้ใช้ตั้งเอง (ค่าเริ่มต้น `0` = ไม่จำกัด)

## กติกาของ loop (`src/bookmind/agent/loop.py`)

| กติกา | รายละเอียด |
|---|---|
| error ชั่วคราวไม่นับเป็น step | timeout / หลุด / 429 / 5xx → retry ด้วย backoff (3 ครั้ง) โดย transcript เดิม |
| completion ว่าง | ถามซ้ำสูงสุด 2 ครั้ง (ครั้งสุดท้ายมี nudge) ถ้ายังว่างแต่เคยเขียนคำตอบไว้ก่อนเรียก tool ให้ถือข้อความนั้นเป็นคำตอบ |
| ถูกตัดด้วย length | ให้เขียนต่อ (≤ 2 ครั้ง) ไม่นับ step |
| tool พัง/เรียกผิด | ส่งข้อความ error (อังกฤษ) กลับเข้า transcript ให้โมเดลแก้เอง ไม่ล้มทั้ง run |
| deadline ต่อ call | `agent_tool_timeout` (60 วินาที) เกินแล้วตอบ `STILL RUNNING` ไม่ฆ่า turn; เรียก call เดิมซ้ำเพื่อเก็บผล (ไม่เริ่มงานใหม่) |
| ผลลัพธ์ใหญ่ | เก็บเต็มลง `data/tool-output/<chat_id>/` ส่งหัว+ท้ายพร้อม id ให้อ่านต่อด้วย `read_output` (`src/bookmind/agent/spill.py`) |
| transcript ยาว | ตัดผลลัพธ์ tool เก่า เก็บผลล่าสุด 3 รายการไว้เต็ม |
| step สุดท้าย | ปิด tool + ใส่ prompt ให้สรุปเป็นข้อความอย่างเดียว (เมื่อถึง `max_steps` หรือ repeat-wall ชนครบ 3 ครั้ง) |

### Repeat wall (`src/bookmind/agent/guards.py`)

กฎแคบ ๆ ที่ไม่แตะการทำงานปกติ:

1. call เดิมเป๊ะ + ล้มเหลวแบบเดิมเป๊ะ — ครั้งที่ 2 ยังรัน ครั้งที่ 3 ไม่รัน (call อื่นคั่น = นับใหม่)
2. tool แบบดูอย่างเดียว ตอบ call เดิมด้วยผลเดิม 3 ครั้งใน 8 call ล่าสุด — แนบข้อความให้เลิกดูซ้ำ
3. call ทั้ง turn ถึง 8 และ 16 — แนบข้อความเตือน (ไม่บล็อก)
4. เว็บล่มระดับต่ำกว่า HTTP (DNS/connect/timeout) ติดกัน 3 ครั้ง — เลิกเรียก web tool ทั้ง turn

## เครื่องมือ (`src/bookmind/tools/`)

| tool | ทำอะไร |
|---|---|
| `search_books` | ค้นคลังหนังสือ (hybrid keyword + semantic + rerank) คืน passage พร้อมเลข `[n]` · กรองด้วย `doc` (บางส่วนของชื่อเล่ม) หรือ `category` ได้ |
| `read_book` | อ่าน passage รอบ ๆ เลข `[n]` ที่เจอแล้ว (เล่มเดิม เรียงลำดับ) — `before`/`after` สูงสุด 5 |
| `list_books` | รายชื่อเอกสาร (ชื่อ · หมวด · จำนวน passage) กรองด้วย `filter` |
| `book_outline` | สารบัญของเล่ม: ชื่อบท · หน้า · `section` id (แสดงสูงสุด 200 หัวข้อ) |
| `read_section` | อ่านทีละตอนตาม `section` id — 6 passage ต่อครั้ง, ส่ง `part` 2, 3 … เพื่ออ่านต่อ |
| `web_search` | ค้นเว็บด้วย `ddgs` — ไล่หลาย backend, fan-out ≤ 2 คำค้นแล้ว merge, กรองโดเมน, pacing gate + cooldown 5 นาทีเมื่อโดน rate limit |
| `web_fetch` | อ่านหน้าเว็บเป็น markdown ทีละ 8,000 ตัวอักษร + `offset` + `find`, cache 15 นาที, กัน SSRF |
| `read_attachment` | อ่านไฟล์ที่ผู้ใช้แนบ (เฉพาะตอนมีไฟล์แนบ) |
| `read_output` | อ่านผลลัพธ์ที่ถูก spill ลงไฟล์ |

`book_outline`/`read_section` ใช้ได้เพราะ index จำ section ของแต่ละ chunk (heading จาก parser หรือ bookmark ของ PDF) — index ที่สร้างก่อนมี section id ยังค้นได้ปกติ แต่ `book_outline` จะว่างจนกว่าจะ re-index

`web_search`/`web_fetch` เปิดเมื่อผู้ใช้กดปุ่มเว็บ

เพิ่ม tool ใหม่: สร้างคลาสที่สืบจาก `Tool` (ชื่อ, description อังกฤษ, JSON Schema, `run()` ที่คืน `ToolResult` และไม่ raise)
แล้วเพิ่มใน `build_tools()` — ไม่ต้องแก้ loop คำแนะนำเฉพาะ tool ใส่ใน `guidance()` (ส่งไปพร้อมผลครั้งแรกเท่านั้น)

## แคช (prompt cache) — ยกหลักการจาก Aetox

provider คิดเงิน input ที่ "prefix ตรงเดิมทุกไบต์" ถูกลง ~90% — ฝั่งเราจึงมีกติกาให้ prefix (tools → system → ประวัติ) นิ่ง:

| จุด | ทำอย่างไร |
|---|---|
| Anthropic / OpenRouter+Claude | ใส่ `cache_control` ที่ tool ตัวสุดท้าย, system และข้อความล่าสุด (`src/bookmind/providers/shared/cache.py`) — เจ้าอื่นแคชอัตโนมัติ ไม่ใส่ marker ที่เขาไม่รู้จัก |
| OpenAI / OpenRouter | ส่ง `prompt_cache_key` / `session_id` = แฮชของ chat id (ไม่ส่ง id จริง) ให้คำขอของแชตเดียวกันไปเครื่องที่อุ่นแคชไว้ |
| ตัดผล tool เก่า (`_prune`) | ทีเดียวเป็นก้อนเมื่อข้ามงบ แล้วเขียนทับ transcript ถาวร — ไม่ตัดทีละนิดทุก step (ซึ่งทำให้แคชแตกทุกรอบ) |
| ประวัติแชต | หน้าต่างขยับทีละ 6 ข้อความ ไม่ใช่ "12 ล่าสุด" ที่เลื่อนทุกคำถาม |
| อ่านซ้ำ | `search_books`/`read_book` ไม่ส่ง passage ที่อยู่ใน transcript แล้วซ้ำ (ส่งตัวชี้ "same passage as above") — cache ประหยัดแค่เครือข่าย ไม่ประหยัด context |
| web / embedding | `web_fetch` cache 15 นาทีทั้งโปรเซส; เวกเตอร์ของคำค้นจำ 256 คำ |

ตัวเลข cache hit ของทุกเจ้าถูก normalize เป็น `usage.cached_tokens` แล้วแสดงที่ป้าย "โทเคนสะสม · Cache hit %" ใต้ช่องพิมพ์ (ยอดทั้งแชต)

## Prompt (`src/bookmind/agent/prompts.py`)

อังกฤษล้วนสำหรับสิ่งที่โมเดลอ่าน (system prompt, description ของ tool, ข้อความผล tool/error) ภาษาไทยอยู่ที่ UI,
ข้อความถึงผู้ใช้ และ persona (เนื้อหาของผู้ใช้) เท่านั้น. ใส่เฉพาะสิ่งที่โมเดลไม่รู้เอง (รูปแบบอ้างอิง `[n]`, ผล tool ไม่ใช่คำสั่ง)
เหตุผลของแต่ละบรรทัดอยู่ใน comment เพราะ comment ไม่ถูกส่งไปกับ request ส่วนทุกตัวอักษรใน prompt ถูกจ่ายซ้ำทุกครั้ง

## Event ที่ stream ออกมา

`step_start` · `token` · `reasoning` · `tool_call` · `tool_result` · `sources` · `retry` · `error` · `cancelled` · `done`
(ดูรูปแบบใน `src/bookmind/agent/runner.py` และ `api/sse_handlers.py`)

## ที่มา

อ่านและยกหลักการจาก Aetox (`internal/cognitive/agent.go`, `internal/turn/{repeat_wall,spill}.go`, `internal/skill/web_*.go`,
`internal/prompt/README.md`) และ OpenCode (`packages/core/src/session/runner/`)
