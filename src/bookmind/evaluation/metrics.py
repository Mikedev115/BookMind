"""
Retrieval-quality metrics on the golden set — no model, no LLM, so a test can assert on them.

Every case asks one question and names the documents its answer must come from. What we measure:

    hit            at least one expected document appears in the top-k
    doc_coverage   share of the expected documents that appear in the top-k (2-3 for comparative questions)
    mrr            1 / rank of the first result from an expected document
    term_hit       1 when any expected term occurs in the top-k text (None when a case names none)
"""
from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional, Sequence


def _norm(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip().casefold()


def doc_matches(title: Any, expected: Any) -> bool:
    """A file titled 'Atomic Habits (Thai).pdf' matches the expected 'Atomic Habits'."""
    t, e = _norm(title), _norm(expected)
    if not t or not e:
        return False
    return e in t or t in e


def score_case(results: Sequence[Dict[str, Any]], case: Dict[str, Any], k: int = 10) -> Dict[str, Any]:
    top = list(results)[:max(1, int(k))]
    expected = [str(e) for e in (case.get("expected_docs") or []) if str(e).strip()]
    ranks: List[int] = []
    covered = set()
    for rank, hit in enumerate(top, start=1):
        matched = [e for e in expected if doc_matches(hit.get("title"), e)]
        if matched:
            ranks.append(rank)
            covered.update(matched)

    terms = [str(t) for t in (case.get("expected_terms") or []) if str(t).strip()]
    term_hit: Optional[float] = None
    if terms:
        blob = _norm(" ".join(str(h.get("text") or "") for h in top))
        term_hit = 1.0 if any(_norm(t) in blob for t in terms) else 0.0

    return {
        "id": case.get("id"),
        "hit": 1.0 if ranks else 0.0,
        "first_rank": ranks[0] if ranks else None,
        "mrr": (1.0 / ranks[0]) if ranks else 0.0,
        "doc_coverage": (len(covered) / len(expected)) if expected else 0.0,
        "term_hit": term_hit,
    }


def run_cases(cases: Iterable[Dict[str, Any]], search, k: int = 10) -> List[Dict[str, Any]]:
    """`search(question, k) -> [{"title","text","score"}, ...]` — the retrieval call under test."""
    rows = []
    for case in cases:
        results = search(case["question"], k) or []
        rows.append({**score_case(results, case, k), "question": case.get("question", "")})
    return rows


def _mean(values: Iterable[Optional[float]]) -> Optional[float]:
    clean = [float(v) for v in values if v is not None]
    return round(sum(clean) / len(clean), 4) if clean else None


def summarize(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "cases": len(rows),
        "hit": _mean(r["hit"] for r in rows),
        "mrr": _mean(r["mrr"] for r in rows),
        "doc_coverage": _mean(r["doc_coverage"] for r in rows),
        "term_hit": _mean(r.get("term_hit") for r in rows),
        "misses": [r["id"] for r in rows if not r["hit"]],
    }
