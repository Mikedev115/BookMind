# Third-Party Notices

โค้ดของ BookMind เป็น [MIT](LICENSE) — ไฟล์นี้ระบุสิ่งที่โปรเจกต์พึ่งพาและไลเซนส์ของแต่ละตัว
เวอร์ชันที่ระบุคือเวอร์ชันที่ติดตั้งและรันเทสต์บนเครื่องผู้พัฒนา ณ 10 ธ.ค. 2026

## Python — runtime (requirements.txt)

| แพ็กเกจ | เวอร์ชันที่ทดสอบ | ไลเซนส์ |
|---|---|---|
| fastapi | 0.163.1 | MIT |
| uvicorn | 0.54.0 | BSD-3-Clause |
| python-multipart | 0.0.33 | Apache-2.0 |
| sse-starlette | 3.7.0 | BSD-3-Clause |
| httpx | 0.28.1 | BSD-3-Clause |
| python-dotenv | 1.2.4 | BSD-3-Clause |
| sentence-transformers | 6.3.0 | Apache-2.0 |
| transformers | 5.23.0 | Apache-2.0 |
| qdrant-client | 1.20.0 | Apache-2.0 |
| rank-bm25 | 0.2.2 | Apache-2.0 |
| pythainlp | 5.4.0 | Apache-2.0 |
| torch | 2.11.0 | BSD-3-Clause |
| torchvision | 0.26.0 | BSD-3-Clause |
| numpy | 2.5.4 | BSD-3-Clause (และ 0BSD, MIT, Zlib, CC0-1.0 ตามส่วนประกอบ) |
| pandas | 3.1.1 | BSD-3-Clause |
| openpyxl | 3.1.5 | MIT |
| python-pptx | 1.0.2 | MIT |
| python-docx | 1.2.0 | MIT |
| PyMuPDF | 2.1 | **AGPL-3.0 หรือไลเซนส์พาณิชย์ของ Artifex** — ดูหัวข้อถัดไป |
| beautifulsoup4 | 4.15.0 | MIT |
| ddgs | 9.16.1 | MIT |
| trafilatura | 2.3.1 | Apache-2.0 |
| tqdm | 4.70.1 | MPL-2.0 AND MIT |

## Python — dev / ไม่บังคับ

| แพ็กเกจ | ไลเซนส์ | หมายเหตุ |
|---|---|---|
| pytest | MIT | dev เท่านั้น (`pip install -e .[test]`) |
| docling | MIT | parser slot เลือกใช้ (`PDF_PARSER=docling`, และ .docx/.pptx/.xlsx/.html/.epub ผ่าน `DOCLING_FORMATS`) — อยู่ใน `[project.optional-dependencies] parsers = ["docling==2.155.0"]`; `available()` ตรวจก่อนใช้ |
| pytesseract + ไบนารี Tesseract | Apache-2.0 | OCR slot เลือกใช้ (`OCR_ENGINE=tesseract`) — ต้องติดตั้งไบนารีและ traineddata เอง |

## ฝั่งเว็บ

| ของ | ไลเซนส์ | หมายเหตุ |
|---|---|---|
| marked.js 12.0.2 | MIT | โหลดจาก jsDelivr CDN ในหน้าแชต (`<script src=…marked.min.js>`) — ไม่ได้ bundle ไว้ใน repo |
| ไอคอน | — | `src/bookmind/web/static/icons.svg` เป็นของโปรเจกต์เอง |
| ฟอนต์ | — | ใช้ฟอนต์ของระบบ (Inter ถ้ามี) — ไม่ได้แจกไฟล์ฟอนต์ |

## โมเดล

โมเดลไม่ได้อยู่ใน repo — ผู้ใช้ดาวน์โหลดเองจาก Hugging Face
ไลเซนส์ของโมเดลให้ดูที่บัตรโมเดลของแต่ละตัว:

- `Qwen/Qwen3-Embedding-0.6B`
- `Qwen/Qwen3-Reranker-0.6B`

## ⚠️ PyMuPDF — AGPL-3.0

PyMuPDF เป็นไลเซนส์คู่: **GNU AGPL-3.0 หรือไลเซนส์พาณิชย์จาก Artifex**
(อ่านได้จาก `COPYING` ในแพ็กเกจที่ติดตั้ง)

- โปรเจกต์นี้ติดตั้งผ่าน pip และ **ไม่ bundle ไบนารีของ PyMuPDF** มากับ repo — โค้ด BookMind จึงยังเป็น MIT ได้
- ถ้าคุณเผยแพร่ **ไบนารีหรือชุดติดตั้งที่รวม PyMuPDF** (เช่น PyInstaller, ตัวติดตั้งสำหรับผู้ใช้ทั่วไป)
  งานที่เผยแพร่นั้นต้องปฏิบัติตาม AGPL-3.0 (รวมถึงการเปิดโค้ด) หรือซื้อไลเซนส์พาณิชย์จาก Artifex
- ถ้าจะแจกไบนารีแบบไม่ผูก AGPL ต้องเปลี่ยนทั้ง probe ที่ `src/bookmind/ingest/router.py`
  และ parser `pymupdf` ใน `src/bookmind/ingest/adapters/` — `PDF_PARSER=docling` อย่างเดียวไม่พอ
  เพราะ router ยัง probe ด้วย PyMuPDF ก่อนเลือก parser

## การอัปเดตไฟล์นี้

เมื่อเพิ่มหรือเปลี่ยน dependency ให้รันคำสั่งนี้แล้วอัปเดตตาราง (พิมพ์ไลเซนส์จาก metadata จริง ไม่เดา):

```bash
.venv/bin/python - <<'PY'
from importlib.metadata import distribution
for n in "fastapi uvicorn qdrant-client PyMuPDF".split():
    d = distribution(n)
    print(n, d.version, d.metadata.get("License-Expression") or d.metadata.get("License"))
PY
```

ไลเซนส์ของ dependency ที่เป็น Apache-2.0 ต้องคง NOTICE ของต้นทางไว้เมื่อแจกจ่าย — ตารางนี้คือที่เก็บรวบรวม
