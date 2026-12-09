#!/usr/bin/env python3
"""
Run the golden set under several retrieval policies and print one table.

    python scripts/eval_sweep.py                 # weighted/rrf x auto/always
    python scripts/eval_sweep.py --k 5 --out storage/eval/sweep.json

The point is to decide from numbers whether HYBRID_MERGE / RERANK_MODE should change. The
defaults stay what they are until a row here is clearly better; a change without this table is
a guess.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bookmind import config
from bookmind.evaluation.golden import load_golden
from bookmind.evaluation.metrics import run_cases, summarize

COMBOS = [("weighted", "auto"), ("weighted", "always"), ("rrf", "auto"), ("rrf", "always")]


def _override(name: str, value):
    """Shadow config's lazy lookup for the duration of one run; returns a restore callback."""
    had = name in config.__dict__
    old = config.__dict__.get(name)
    config.__dict__[name] = value

    def restore():
        if had:
            config.__dict__[name] = old
        else:
            config.__dict__.pop(name, None)
    return restore


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="วัด golden set ภายใต้นโยบาย retrieval หลายแบบ")
    parser.add_argument("--golden", default=os.path.join("eval", "golden.jsonl"))
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--out", default="")
    args = parser.parse_args(argv)

    try:
        cases = load_golden(args.golden)
    except (OSError, ValueError) as e:
        print(f"อ่าน golden set ไม่ได้: {e}")
        return 2

    from bookmind.rag.index_meta import IndexMismatchError
    from bookmind.rag.pipeline import RetrievalPipeline

    pipeline = RetrievalPipeline()
    try:
        pipeline.load_index()
    except FileNotFoundError:
        print("ยังไม่มี index ให้วัด — สร้างก่อนด้วย: python build_index.py")
        return 2
    except IndexMismatchError as e:
        print(f"index ที่มีใช้กับค่าตั้งปัจจุบันไม่ได้ — ต้อง rebuild: {e}")
        return 2

    search = lambda question, k: pipeline.search_detailed(question, top_k=k)   # noqa: E731
    rows = []
    for merge, mode in COMBOS:
        restore_merge = _override("HYBRID_MERGE", merge)
        restore_mode = _override("RERANK_MODE", mode)
        started = time.time()
        try:
            summary = summarize(run_cases(cases, search, args.k))
        finally:
            restore_mode()
            restore_merge()
        summary.update({"hybrid_merge": merge, "rerank_mode": mode,
                        "seconds": round(time.time() - started, 2)})
        rows.append(summary)

    print(f"| merge | rerank | hit@{args.k} | MRR | coverage | misses | seconds |")
    print("|---|---|---|---|---|---|---|")
    for row in rows:
        print(f"| {row['hybrid_merge']} | {row['rerank_mode']} | {row['hit']} | {row['mrr']} | "
              f"{row['doc_coverage']} | {len(row['misses'])} | {row['seconds']} |")
    print(f"\nindex {len(pipeline.data)} chunk · {len(cases)} เคส · k={args.k}")

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=2)
        print(f"เขียนผลไว้ที่ {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
