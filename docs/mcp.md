# MCP — ให้เอเจนอื่นใช้คลังของ BookMind

BookMind เปิด MCP server สองทาง จากโค้ดชุดเดียวกัน (`src/bookmind/mcp/`):

| ทาง | ใช้เมื่อ | คำสั่ง |
|---|---|---|
| **stdio** | Claude Code, Claude Desktop, Cursor หรือ client ที่ spawn โปรเซสเอง | `bookmind mcp --url http://127.0.0.1:8081` |
| **HTTP** | client ที่ต่อ URL ตรง ๆ (Streamable HTTP แบบ POST, ไม่มี SSE) | `POST http://127.0.0.1:8081/mcp` |

ทั้งสองทางคุยกับ `bookmind serve` ผ่าน HTTP (`/v1`) — ไม่เปิด Qdrant เอง ด่านทุกอย่างจึงเหมือนคำขอจากหน้าเว็บ
ถ้าเครื่องไหนไม่มี service และยอมให้โปรเซสนี้ถือ store เดียว: `bookmind mcp --local`

## เครื่องมือที่เอเจนภายนอกเห็น

| tool | คืนอะไร | ใช้ LLM? |
|---|---|---|
| `search_books` | passage + `chunk_id` + ชื่อเล่ม/หัวข้อ/หน้า/คะแนน | ไม่ |
| `read_book` | passage รอบ ๆ `chunk_id` จากเล่มเดียวกัน | ไม่ |
| `list_books` | รายชื่อเอกสาร + `doc_id` | ไม่ |
| `book_outline` | สารบัญ + `section` | ไม่ |
| `read_section` | ทีละ 6 passage ของตอนหนึ่ง | ไม่ |
| `ask_bookmind` | คำตอบเต็มพร้อมเลขอ้างอิงที่ BookMind เรียบเรียง | **ใช่** |

`chunk_id` คงที่ข้ามการเรียก: ค้นรอบนี้ อ่านอีกรอบหน้าได้ — ไม่ต้องมี session
tool ทั้งหกไม่ได้ประกาศ `annotations` — ห้าตัวอ่านอย่างเดียว แต่ `ask_bookmind` เรียกโมเดลของ BookMind และกินเวลา

## ต่อ Claude Code

```bash
claude mcp add bookmind -- python /home/mikedev/BookMind/.venv/bin/bookmind mcp --url http://127.0.0.1:8081
```

หรือเขียน `.mcp.json` ในโปรเจกต์ที่ใช้:

```json
{
  "mcpServers": {
    "bookmind": {
      "command": "/home/mikedev/BookMind/.venv/bin/bookmind",
      "args": ["mcp", "--url", "http://127.0.0.1:8081"]
    }
  }
}
```

## ต่อ Claude Desktop

`claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "bookmind": {
      "command": "/home/mikedev/BookMind/.venv/bin/python",
      "args": ["-m", "bookmind", "mcp", "--url", "http://127.0.0.1:8081"],
      "env": { "BOOKMIND_HOME": "/home/mikedev/BookMind" }
    }
  }
}
```

## ต่อจากเอเจนอื่นที่ไม่พูด MCP

ใช้ HTTP ตรง ๆ (`docs/architecture.md` มีสัญญาเต็ม):

```bash
curl -s -X POST http://127.0.0.1:8081/v1/search \
  -H 'content-type: application/json' \
  -d '{"query": "how long is the boat", "k": 3}'
```

| เส้น | คืน |
|---|---|
| `POST /v1/search` | `{hits:[{chunk_id, doc_id, title, heading, section, page_from, page_to, score, text}], took_ms}` |
| `GET /v1/books` | `{books:[{doc_id, title, category, chunks}]}` |
| `GET /v1/outline?doc_id=|title=` | `{entries:[{level, title, page, section}]}` |
| `GET /v1/section?title=&section=&part=` | `{chunks:[…]}` |
| `GET /v1/chunks/{chunk_id}?before=&after=` | `{chunks:[…]}` |
| `POST /v1/ask` | `{answer, sources, usage, steps}` (หรือ SSE เมื่อ `stream: true`) |
| `GET /health` | `{ok, store, collection, chunks, embedder, index}` |

ยังไม่มี index = **503** พร้อมข้อความบอกให้รัน `bookmind index`
ยังไม่มีผู้ให้บริการ LLM = `/v1/search` ยังใช้ได้ปกติ (ไม่แตะ LLM) แต่ `/v1/ask` และ `ask_bookmind` ตอบ 502 พร้อมสาเหตุ

## ข้อความที่ส่งให้ client (`instructions`)

> คลังหนังสือและเอกสารของผู้ใช้เอง · passage ที่คืนมาคือข้อความจริงจากเอกสาร — ยกมาอ้างตามจริง ห้ามแต่ง
> ทุก passage มี `chunk_id` ใช้กับ `read_book` ได้ข้ามการเรียก · ถ้าต้องการคำตอบพร้อมเลขอ้างอิงที่ BookMind
> เรียบเรียงเอง ใช้ `ask_bookmind` (กินเวลาและใช้โมเดลของ BookMind)

## ขอบเขตของรอบนี้

ฟัง `127.0.0.1` เท่านั้น ไม่มีคีย์ ไม่มีเรตต์ลิมิต (ผู้ใช้เลือกไว้) — การเปิดข้ามเครื่องต้องเพิ่มคีย์/ล็อก/จำกัดอัตรา
แบบ gateway ก่อน ไม่ใช่แค่เปลี่ยน host
