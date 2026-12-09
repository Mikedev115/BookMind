"""Golden set loader, retrieval metrics and the eval CLI — no model, no index needed.

The metrics are the only thing that may justify a change to chunking/hybrid/rerank, so they are
tested like scoring code: hand-computed expectations, not "looks about right".
"""
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from bookmind.evaluation.golden import load_golden
from bookmind.evaluation.metrics import doc_matches, run_cases, score_case, summarize

GOLDEN = os.path.join(ROOT, "eval", "golden.jsonl")


def hit(title, text="ข้อความ"):
    return {"title": title, "text": text, "score": 1.0}


# ── golden set ──────────────────────────────────
def test_shipped_golden_set_is_valid_and_big_enough():
    cases = load_golden(GOLDEN)
    assert len(cases) >= 25
    assert len({c["id"] for c in cases}) == len(cases)
    assert sum(1 for c in cases if len(c["expected_docs"]) > 1) >= 10   # comparative questions


def test_broken_line_says_which_line(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"id":"a","question":"q","expected_docs":["X"]}\n{oops\n', encoding="utf-8")
    with pytest.raises(ValueError) as err:
        load_golden(str(path))
    assert "บรรทัด 2" in str(err.value)


def test_duplicate_id_is_refused(tmp_path):
    path = tmp_path / "dup.jsonl"
    line = '{"id":"a","question":"q","expected_docs":["X"]}'
    path.write_text(line + "\n" + line + "\n", encoding="utf-8")
    with pytest.raises(ValueError) as err:
        load_golden(str(path))
    assert "ซ้ำ" in str(err.value)


def test_empty_file_is_an_error_not_an_empty_success(tmp_path):
    path = tmp_path / "empty.jsonl"
    path.write_text("# only a comment\n\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_golden(str(path))


# ── metrics ─────────────────────────────────────
def test_doc_matches_is_substring_both_ways():
    assert doc_matches("Atomic Habits (ไทย).pdf", "Atomic Habits")
    assert doc_matches("Atomic Habits", "atomic habits")
    assert not doc_matches("Deep Work", "Atomic Habits")
    assert not doc_matches("", "Atomic Habits")


def test_score_case_hit_coverage_and_mrr():
    case = {"id": "c1", "expected_docs": ["Atomic Habits", "The 7 Habits of Highly Effective People"]}
    results = [hit("Deep Work"), hit("Atomic Habits"), hit("The 7 Habits of Highly Effective People")]
    row = score_case(results, case, k=10)
    assert row["hit"] == 1.0
    assert row["first_rank"] == 2
    assert row["mrr"] == pytest.approx(0.5)
    assert row["doc_coverage"] == pytest.approx(1.0)


def test_score_case_miss_is_a_zero_not_an_error():
    row = score_case([hit("Deep Work")], {"id": "c2", "expected_docs": ["Sapiens"]}, k=10)
    assert row == {"id": "c2", "hit": 0.0, "first_rank": None, "mrr": 0.0,
                   "doc_coverage": 0.0, "term_hit": None}


def test_partial_coverage_of_a_two_book_question():
    case = {"id": "c3", "expected_docs": ["Atomic Habits", "Sapiens"]}
    row = score_case([hit("Atomic Habits")], case, k=10)
    assert row["doc_coverage"] == pytest.approx(0.5)
    assert row["hit"] == 1.0


def test_k_cuts_the_list():
    case = {"id": "c4", "expected_docs": ["Sapiens"]}
    results = [hit("Deep Work"), hit("Deep Work"), hit("Sapiens")]
    assert score_case(results, case, k=2)["hit"] == 0.0
    assert score_case(results, case, k=3)["hit"] == 1.0


def test_term_hit_is_any_of_the_terms():
    case = {"id": "c5", "expected_docs": ["Sapiens"], "expected_terms": ["เกษตร", "agriculture"]}
    assert score_case([hit("Sapiens", "การปฏิวัติเกษตรกรรม")], case)["term_hit"] == 1.0
    assert score_case([hit("Sapiens", "nothing here")], case)["term_hit"] == 0.0


def test_run_cases_asks_the_search_for_each_question():
    asked = []

    def search(question, k):
        asked.append((question, k))
        return [hit("Atomic Habits")]

    cases = [{"id": "a", "question": "q1", "expected_docs": ["Atomic Habits"]},
             {"id": "b", "question": "q2", "expected_docs": ["Sapiens"]}]
    rows = run_cases(cases, search, k=7)
    assert asked == [("q1", 7), ("q2", 7)]
    assert [r["id"] for r in rows] == ["a", "b"]
    assert rows[0]["question"] == "q1"


def test_summarize_means_and_lists_misses():
    rows = [{"id": "a", "hit": 1.0, "mrr": 1.0, "doc_coverage": 1.0, "term_hit": 1.0},
            {"id": "b", "hit": 0.0, "mrr": 0.0, "doc_coverage": 0.5, "term_hit": None}]
    summary = summarize(rows)
    assert summary["cases"] == 2
    assert summary["hit"] == pytest.approx(0.5)
    assert summary["mrr"] == pytest.approx(0.5)
    assert summary["doc_coverage"] == pytest.approx(0.75)
    assert summary["term_hit"] == pytest.approx(1.0)     # None is skipped, not counted as 0
    assert summary["misses"] == ["b"]


# ── CLI ─────────────────────────────────────────
def test_cli_help_runs():
    result = subprocess.run([sys.executable, "scripts/eval_retrieval.py", "--help"],
                            cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0
    assert "--golden" in result.stdout


def test_cli_explains_a_missing_index_without_a_traceback(tmp_path):
    from bookmind.rag.index_meta import IndexPaths
    from bookmind import config
    if os.path.exists(IndexPaths(config.STORAGE_DIR, config.INDEX_NAME).store):
        pytest.skip("a real index exists here; this test needs an empty storage/")

    golden = tmp_path / "g.jsonl"
    golden.write_text(json.dumps({"id": "a", "question": "q", "expected_docs": ["X"]}) + "\n",
                      encoding="utf-8")
    result = subprocess.run([sys.executable, "scripts/eval_retrieval.py", "--golden", str(golden)],
                            cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert result.returncode == 2
    assert "ยังไม่มี index" in result.stdout
    assert "Traceback" not in result.stderr
