# เอกสารหลายฉบับ/ปี — ฉบับ (edition), สถานะ และนโยบายการค้น

คลังหนึ่งใบมีเอกสารเรื่องเดียวกันหลายปีได้ (คู่มือ 2565 กับ 2567, กฎหมายฉบับเดิมกับฉบับรวมเล่ม)
เอกสารนี้กำหนดว่า BookMind รู้ได้อย่างไรว่าอันไหนคือ "ฉบับใช้อยู่" และทำอะไรเมื่อไม่รู้

## หลักที่ยึด (จากของจริง)

| แหล่ง | หลัก |
|---|---|
| ISO 9001:2015 §7.5.3 *control of documented information* | เอกสารที่เลิกใช้ต้อง **recognise ได้** และกัน **unintended use** — เก็บไว้ได้ แต่ต้องรู้ว่ามันคืออะไร |
| legislation.gov.uk (point-in-time) | แยก *as-enacted* กับ *revised as at <date>* และแยกการแก้ไขที่ยังไม่บังคับใช้ออกมาบอก |
| EUR-Lex consolidated | ทุกฉบับ consolidated มีวันที่ในชื่อ และระบุว่าไม่ใช่ฉบับทางการ |
| `D:\Ajarn-Kongkul\thai-gov-kb` | `kind` ต่อเอกสาร + `validity_note` + รายการ excluded พร้อมเหตุผล + sha256 กันสำเนา |

**นโยบาย**: จัดอันดับฉบับ `current` ก่อน, **หนึ่งชุดฉบับคืนได้ฉบับเดียวต่อคำตอบ**, ฉบับ `expired` ถูกกันออก
*แต่บอกว่ากัน* — ไม่มีกรณีไหนที่ของเก่าถูกซ่อนเงียบ ๆ

## ฟิลด์

| DB (`documents`) | payload ของ chunk | ความหมาย |
|---|---|---|
| `family TEXT` | `family` | คีย์ชุดฉบับ — เล่มต่างปีของเรื่องเดียวกันใช้ค่าเดียวกัน |
| `edition_year INTEGER` | `year` | **ค.ศ.** (แสดง พ.ศ. ที่ชั้นบน) |
| `edition_status TEXT` | `edition_status` | `current` · `superseded` · `draft` · `expired` · `unknown` · `duplicate` |
| `valid_from` / `valid_to TEXT` | `valid_to` | วันที่มีผล/สิ้นผล; `valid_to` ที่ผ่านแล้ว ⇒ `expired` คำนวณตอนค้น |
| `content_hash TEXT` | — | sha256 ของข้อความที่ parser อ่านได้ (ก่อนเติม prefix ชื่อเรื่อง) |
| `supersedes INTEGER` | — | id ของเล่มที่ถูกแทนที่โดยเล่มนี้ |

`status` เดิมของตารางคือ **สถานะการนำเข้า** (pending / PROCESSING / COMPLETED / ERROR / DUPLICATE)
คนละอันกับ `edition_status` — ห้ามใช้แทนกัน

## การอ่านปี (ไทย/คริสต์)

- เลขไทย ๐–๙ แปลงเป็นอารบิกก่อน
- ตัวเลข 4 หลัก ≥ 2400 = พ.ศ. → ลบ 543 · < 2400 = ค.ศ. ตามเดิม
- ปี 2 หลักต้องมีคำนำ (`ปี`, `พ.ศ.`, `ปีที่`): `00–69` → 2500+yy, `70–99` → 2400+yy
- ช่วงปี `2565–2569` → ใช้ปีสิ้นสุด; หลายปีในชื่อเดียว → ใช้ปีใหม่สุด
- ปีก่อน พ.ศ. 2484 ให้เตือนว่าอาจคลาดเคลื่อน 1 ปี
- อ่านไม่ได้/กำกวม → `edition_year = NULL`, สถานะ `unknown` **ไม่เดา**

## ชุดฉบับ (family)

`platform/editions.py::family_key` = ชื่อที่ normalize แล้ว (ตัดปี, `ฉบับ`, `revised`, `copy`, เครื่องหมาย)
+ `#volN` ถ้ามี `เล่ม N` / `part N` + สคริปต์ `[th]`/`[latin]`

- "คู่มือพนักงาน 2565" = "คู่มือพนักงาน 2567 (ฉบับปรับปรุง)" → ชุดเดียวกัน
- "คู่มือพนักงาน เล่ม 2" → คนละชุด
- "Employee Handbook 2567" → คนละชุด (คนละภาษา)
- "พ.ร.บ.จัดซื้อจัดจ้าง … 2560" = "… 2560 (ฉบับรวมเล่ม)" → ชุดเดียวกัน

การรวมชุดเป็น **ข้อเสนอ** ไม่ใช่การรวมอัตโนมัติ: ขั้นนี้ใช้ค่า derived ตอน ingest และให้คนยืนยันในคิว (UI)

## ตอนแปรง (ingest)

1. parse → `content_hash`; ถ้าตรงกับเอกสาร COMPLETED ที่มีอยู่ → แถวใหม่เป็น `status=DUPLICATE`,
   `edition_status=duplicate`, `error_message="ข้อความซ้ำกับเอกสาร #N"` และ **ไม่เพิ่ม chunk**
2. ปี: ฟอร์ม → ชื่อไฟล์ → ชื่อเรื่อง → ไม่มี = `unknown`
3. บันทึก `family`, `edition_year`, `edition_status` ลง `documents` + docs json + payload
4. ถ้ามีเล่มปี **ใหม่กว่า** ในชุดเดียวกัน → เล่มเก่าเป็น `superseded` (ไม่ลบ) และเล่มใหม่บันทึก `supersedes`
5. ปีเท่ากัน/อ่านไม่ได้ → ไม่ตัดสิน ปล่อย `unknown` ให้คนเลือก

## ตอนค้น

`search_detailed(query, ..., family=None, year=None, include_superseded=False, include_expired=False)`

1. ค้นตามปกติ (dense + BM25 + rerank) — ไม่กรองในขั้นนี้
2. ตัด `expired` ออก *ถ้ายังเหลืออย่างอื่น*; ถ้าเหลือแต่ของหมดอายุ คืนมาพร้อม warning
3. จัดกลุ่มตาม `family`: เก็บฉบับที่ `current/unknown/draft` (ปีใหม่สุดในกลุ่มนั้น); ถ้าไม่มีเลยจึงใช้
   `superseded` ปีใหม่สุด — **หนึ่งชุด = หนึ่งฉบับ**
4. `year=` หรือ `include_superseded` = ผู้เรียกขอเอง เปิดให้ครบ
5. hit มี `year`, `edition_status`, `family`, `edition_label`; ถ้าทุก hit เก่า/หมดอายุ →
   `editions.validity_warning(rows)` คืนข้อความเตือน

## สัญญาภายนอก

```
POST /v1/search      {"query": "...", "k": 8, "year": 2022, "include_superseded": false, "include_expired": false}
                     → {"hits": [{..., "chunk_id", "year", "edition_status", "edition_label"}], "warning": "…"|null, "took_ms": N}
GET  /v1/books       → {"books": [{..., "year", "edition_status", "family", "edition_label"}]}
POST /api/upload     fields: file, book_title?, category?, year?   → {success, doc_id, status:"pending", edition_year, family}
GET  /api/documents  → แถวเอกสาร + edition_year/edition_status/family/edition_label
```

MCP: `search_books(query, top_k, doc, category, year?, include_superseded?)` — ผลเริ่มต้นขึ้นต้น `⚠ …` เมื่อเจอแต่ฉบับเก่า/หมดอายุ
`list_books` แสดงปี/สถานะท้ายแต่ละรายการ

## สิ่งที่ UI ต้องมี (เจ้าที่รับ UI)

- ช่อง "ปี/ฉบับ" ตอนอัปโหลด (ส่ง `year` เป็น พ.ศ. หรือ ค.ศ. ก็ได้)
- คอลัมน์ "ปี/สถานะ" ในตารางเอกสาร — อ่าน `edition_year`/`edition_label`
- ป้าย "ฉบับเก่า/หมดอายุ" ในผลการค้น (ใช้ `warning` จาก response)
- ปุ่ม "ตั้งเป็นฉบับเก่า" (เขียน `edition_status=superseded` ผ่าน API ที่จะเพิ่ม) และ "รวมเป็นชุด" (แก้ `family`)
- คิว "น่าจะเป็นชุดเดียวกัน" จากชื่อ normalize — แสดงชื่อ+จำนวน chunk ให้คนตัดสิน

## ขอบเขตที่ยังไม่ทำ

- อ่านปีจากเนื้อหาหน้าแรก (ยังใช้ชื่อไฟล์/ฟอร์มเท่านั้น)
- prune collection เก่าหลังเปลี่ยน embedding
- `library_version` ให้เอเจนภายนอกรู้ว่าคลังเปลี่ยน (chunk_id อาจถูก renumber เมื่อลบเล่ม)
