# `bookmind` — คำสั่งทั้งหมด

ติดตั้ง: `.venv/bin/python -m pip install -e .` แล้วคำสั่ง `bookmind` จะอยู่ใน `.venv/bin/`
(หรือใช้ `python -m bookmind` แทนได้ทุกที่)

`bookmind --help` ตอบใน ~30 มิลลิวินาที: คำสั่งโหลดโมดูลของตัวเองเมื่อถูกเรียกเท่านั้น

| คำสั่ง | ทำอะไร | ตัวอย่าง |
|---|---|---|
| `bookmind index` | สร้าง/rebuild index จากเอกสาร | `bookmind index --force` · `bookmind index --source ./books` · `bookmind index --force --via http://127.0.0.1:8081` |
| `bookmind serve` | เปิด service: เว็บ + `/v1` + `POST /mcp` + เจ้าของ index | `bookmind serve --port 8081` |
| `bookmind ask` | ถามคำถามเดียว | `bookmind ask "เรือยาวเท่าไร"` · `--json` · `--local` · `--url URL` · `--provider/--model` |
| `bookmind chat` | คุยต่อเนื่องในเทอร์มินัล | `bookmind chat` แล้วใช้ `/exit` `/reset` `/sources` |
| `bookmind books` | ดูคลังโดยไม่เรียก LLM | `bookmind books list` · `outline <เล่ม>` · `read <chunk_id> --before 2` |
| `bookmind mcp` | MCP server สำหรับเอเจนภายนอก | `bookmind mcp --url http://127.0.0.1:8081` · `--local` |
| `bookmind doctor` | ตรวจ path/index/store/provider | `bookmind doctor` |
| `bookmind eval` | ชุดวัดเดิม (`scripts/`) | `bookmind eval retrieval` · `parsers` · `sweep` |

## ทางที่ `ask` เลือกเอง

1. `--url URL` ถ้าให้มา
2. service ที่ตอบ `/health` ได้ที่ `127.0.0.1:8081`
3. ถ้าไม่มี service — โหลด index ในโปรเซสนี้ (เว้นแต่สั่ง `--local` ไว้แล้ว)

`--local` บังคับข้อ 3 เสมอ ถ้ามี service ถือ store อยู่ จะได้ข้อความไทยบอกให้ใช้ `--via` หรือปิด service

## Exit code

| code | ความหมาย |
|---|---|
| 0 | สำเร็จ (รวม `index` ที่ไม่มีอะไรให้ทำ) |
| 1 | ทำงานไม่สำเร็จ — ข้อความไทยบรรทัดเดียวบน stdout ไม่มี traceback |
| 2 | ใช้คำสั่งผิด (argparse) |
| 3 | ยังไม่มี index — `bookmind index` ก่อน |
| 4 | ผู้ให้บริการ LLM ใช้งานไม่ได้ — เปิด llama.cpp/Ollama หรือตั้ง provider ใน Settings |

## ตัวอย่างจริงบนเครื่องนี้

```bash
$ bookmind doctor
โฟลเดอร์ข้อมูล: /home/mikedev/BookMind
✓ data: /home/mikedev/BookMind/data
✓ index: 5 chunks · embedder Qwen/Qwen3-Embedding-0.6B · keyword bm25 (thai-newmm)
✓    store: qdrant · collection rag_system_qwen_qwen3_embedding_0_6b_1024

$ bookmind books list
1	cooking	2 passages
2	sailing	3 passages
รวม 2 เอกสาร
```

## path เดิมยังใช้ได้ชั่วคราว

`python web_server.py` และ `python build_index.py` ยังทำงาน (shim เรียกคำสั่งใหม่ + พิมพ์บรรทัดเตือน)
— จะถูกถอดในรุ่นถัดไป ให้เปลี่ยนมาใช้ `bookmind serve` / `bookmind index`
