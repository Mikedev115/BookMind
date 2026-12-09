#!/usr/bin/env python3
"""
Compare document readers on the same files — the tool that makes "a new OCR/parser came out" a
ten-minute decision instead of a rewrite.

    python scripts/eval_parsers.py                       # every installed parser on data/samples
    python scripts/eval_parsers.py --dir ~/pdfs --limit 5
    python scripts/eval_parsers.py --ocr typhoon --json --out storage/eval/parsers.json

Columns: pages, characters, Thai share, headings, tables, seconds per page, warnings. A reader
that returns lots of characters but no headings or tables has not made the library better — check
the heading/table columns, not only the character count. Nothing is cached here: the point is to
measure the readers, not the cache.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bookmind.ingest import available_parsers, create_ocr, create_parser
from bookmind.ingest.types import TEXT_PAGE_MIN  # noqa: F401  (documents the "has text" rule)

THAI_FIRST, THAI_LAST = "\u0e00", "\u0e7f"


def thai_share(text: str) -> float:
    letters = [c for c in text if not c.isspace()]
    if not letters:
        return 0.0
    thai = sum(1 for c in letters if THAI_FIRST <= c <= THAI_LAST)
    return round(thai / len(letters), 3)


def describe(doc) -> dict:
    text = "".join(block.text for block in doc.blocks)
    return {
        "parser": doc.parser,
        "pages": doc.pages,
        "chars": len(text),
        "thai_share": thai_share(text),
        "headings": sum(1 for b in doc.blocks if b.kind == "heading"),
        "tables": sum(1 for b in doc.blocks if b.kind == "table"),
        "warnings": list(doc.source.get("warnings") or []),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="เทียบตัวอ่านเอกสาร (parser/OCR) บนไฟล์ชุดเดียวกัน")
    parser.add_argument("--dir", default=os.path.join("data", "samples"))
    parser.add_argument("--parser", action="append", default=[], help="จำกัดเฉพาะ parser นี้ (ใส่ซ้ำได้)")
    parser.add_argument("--ocr", default="none", help="ocr engine ที่จะให้ทุก parser ใช้ (default none)")
    parser.add_argument("--limit", type=int, default=0, help="ไฟล์แรก N ไฟล์ (0 = ทั้งหมด)")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--out", default="")
    args = parser.parse_args(argv)

    files = []
    if os.path.isdir(args.dir):
        files = sorted(os.path.join(args.dir, n) for n in os.listdir(args.dir)
                       if n.lower().endswith(".pdf"))
    if args.limit:
        files = files[:args.limit]
    if not files:
        print(f"ไม่พบไฟล์ PDF ใน '{args.dir}' — วางไฟล์ตัวอย่างไว้ที่นั่นก่อน "
              "(ดูคำอธิบายชุดตัวอย่างใน data/samples/README.md)")
        return 0

    wanted = [p.strip().lower() for p in args.parser if p.strip()]
    parsers = [entry for entry in available_parsers()
               if entry["available"] and (not wanted or entry["name"] in wanted)]
    if not parsers:
        print("ไม่มี parser ที่ติดตั้งให้วัด — ติดตั้งอย่างน้อย PyMuPDF หรือ docling")
        return 0

    ocr = create_ocr(args.ocr)
    rows = []
    for path in files:
        for entry in parsers:
            reader = create_parser(entry["name"])
            started = time.time()
            try:
                doc = reader.parse(path, ocr=ocr, opts={})
                info = describe(doc)
                info["seconds"] = round(time.time() - started, 2)
                info["seconds_per_page"] = round(info["seconds"] / doc.pages, 2) if doc.pages else None
                info["error"] = None
            except Exception as e:                      # one bad reader must not stop the bake-off
                info = {"parser": entry["name"], "pages": 0, "chars": 0, "thai_share": 0.0,
                        "headings": 0, "tables": 0, "warnings": [], "seconds": round(time.time() - started, 2),
                        "seconds_per_page": None, "error": str(e)}
            info["file"] = os.path.basename(path)
            rows.append(info)

    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
    else:
        print("| file | parser | pages | chars | Thai | headings | tables | s/page | note |")
        print("|---|---|---|---|---|---|---|---|---|")
        for row in rows:
            note = row["error"] or ("; ".join(row["warnings"])[:60] or "")
            print(f"| {row['file']} | {row['parser']} | {row['pages']} | {row['chars']} | "
                  f"{row['thai_share']:.2f} | {row['headings']} | {row['tables']} | "
                  f"{row['seconds_per_page'] if row['seconds_per_page'] is not None else '-'} | {note} |")

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=2)
        print(f"เขียนผลไว้ที่ {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
