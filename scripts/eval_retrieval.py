#!/usr/bin/env python3
"""
Measure the retrieval layer against the golden set — no agent, no LLM, no judge.

    python scripts/eval_retrieval.py                 # table + summary
    python scripts/eval_retrieval.py --k 5 --json
    python scripts/eval_retrieval.py --out storage/eval/retrieval.json

Exit 0 = measured, 2 = no usable index (message in Thai, no traceback).
Numbers from this script are the only thing a change to chunking/hybrid/rerank may be justified
by; a change whose numbers did not move is a change to revert.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bookmind.evaluation.golden import load_golden
from bookmind.evaluation.metrics import run_cases, summarize


def _print_table(rows, k):
    print(f"| id | hit@{k} | 1st | coverage | term | question |")
    print("|---|---|---|---|---|---|")
    for row in rows:
        first = row["first_rank"] if row["first_rank"] else "-"
        term = "-" if row["term_hit"] is None else ("ok" if row["term_hit"] else "no")
        question = (row["question"] or "").replace("|", "/")
        if len(question) > 58:
            question = question[:57] + "…"
        print(f"| {row['id']} | {'ok' if row['hit'] else 'MISS'} | {first} | "
              f"{row['doc_coverage']:.2f} | {term} | {question} |")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="วัดคุณภาพ retrieval ของ BookMind ด้วย golden set")
    parser.add_argument("--golden", default=os.path.join("eval", "golden.jsonl"))
    parser.add_argument("--k", type=int, default=10, help="จำนวนผลลัพธ์ที่วัด (default 10)")
    parser.add_argument("--limit", type=int, default=0, help="วัดเฉพาะ N เคสแรก (0 = ทั้งหมด)")
    parser.add_argument("--out", default="", help="เขียนผลเป็น JSON ที่ path นี้")
    parser.add_argument("--json", action="store_true", help="พิมพ์ JSON แทนตาราง")
    args = parser.parse_args(argv)

    try:
        cases = load_golden(args.golden)
    except (OSError, ValueError) as e:
        print(f"อ่าน golden set ไม่ได้: {e}")
        return 2
    if args.limit > 0:
        cases = cases[:args.limit]

    from bookmind.rag.index_meta import IndexMismatchError
    from bookmind.rag.pipeline import RetrievalPipeline

    pipeline = RetrievalPipeline()
    try:
        pipeline.load_index()
    except FileNotFoundError as e:
        print("ยังไม่มี index ให้วัด — สร้างก่อนด้วย: python build_index.py "
              f"(รายละเอียด: {e})")
        return 2
    except IndexMismatchError as e:
        print(f"index ที่มีอยู่ใช้กับค่าตั้งปัจจุบันไม่ได้ — ต้อง rebuild: {e}")
        return 2

    started = time.time()
    rows = run_cases(cases, lambda question, k: pipeline.search_detailed(question, top_k=k), args.k)
    summary = summarize(rows)
    elapsed = round(time.time() - started, 2)
    summary["seconds"] = elapsed
    summary["k"] = args.k
    summary["index_chunks"] = len(pipeline.data)
    summary["generated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")

    if args.json:
        print(json.dumps({"summary": summary, "cases": rows}, ensure_ascii=False, indent=2))
    else:
        _print_table(rows, args.k)
        print()
        print(f"เคส {summary['cases']} · index {summary['index_chunks']} chunk · ใช้เวลา {elapsed}s")
        print(f"hit@{args.k} {summary['hit']} · MRR {summary['mrr']} · "
              f"doc_coverage {summary['doc_coverage']} · term_hit {summary['term_hit']}")
        if summary["misses"]:
            print(f"ไม่เจอเลย: {', '.join(summary['misses'])}")

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"summary": summary, "cases": rows}, f, ensure_ascii=False, indent=2)
        print(f"เขียนผลไว้ที่ {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
