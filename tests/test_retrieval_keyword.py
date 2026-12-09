"""Keyword slot: pluggable tokenizers + BM25 (Thai segmentation bug regression)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bookmind import config
from bookmind.rag.keyword import BM25Retriever
from bookmind.rag.registry import create_keyword_retriever, get_tokenizer, register_tokenizer

import importlib.util
has_pythainlp = importlib.util.find_spec("pythainlp") is not None


@pytest.fixture(autouse=True)
def no_db(monkeypatch):
    monkeypatch.setattr(config, "_db_raw", lambda key: None)
    for v in ("KEYWORD_TOKENIZER", "BM25_VARIANT", "BM25_K1", "BM25_B", "KEYWORD_RETRIEVER"):
        monkeypatch.delenv(v, raising=False)


CORPUS = [
    "ระบบค้นหาข้อมูลหนังสือภาษาไทยช่วยให้ผู้ใช้หาคำตอบได้เร็ว",
    "การปลูกต้นไม้ในกระถางต้องรดน้ำและให้แสงแดดอย่างเพียงพอ",
    "The quick brown fox jumps over the lazy dog",
    "การลงทุนในกองทุนรวมช่วยกระจายความเสี่ยงของพอร์ต",
]


@pytest.mark.skipif(not has_pythainlp, reason="pythainlp not installed")
def test_newmm_segments_thai_into_words():
    toks = get_tokenizer("thai-newmm")[1]("ระบบค้นหาข้อมูลหนังสือภาษาไทย Retrieval-Augmented")
    assert {"ระบบ", "ค้นหา", "ข้อมูล", "หนังสือ"} <= set(toks)
    assert "retrieval" in toks and "augmented" in toks          # English lowercased and split
    assert "ระบบค้นหาข้อมูลหนังสือภาษาไทย" not in toks            # no whole-phrase token (old bug)


def test_simple_tokenizer_documents_the_old_behaviour():
    toks = get_tokenizer("simple")[1]("ระบบค้นหาข้อมูล hello")
    assert toks == ["ระบบค้นหาข้อมูล", "hello"]


def test_char_ngram_gives_overlapping_trigrams_and_whole_ascii_words():
    toks = get_tokenizer("char-ngram")[1]("ค้นหาข้อมูล Retrieval")
    assert "ค้น" in toks and "มูล" in toks and "retrieval" in toks
    assert all(len(t) == 3 or t.isascii() for t in toks)


def test_stopwords_and_single_chars_dropped():
    toks = get_tokenizer("simple")[1]("the cat a b is on the mat")
    assert toks == ["cat", "mat"]


@pytest.mark.parametrize("tokenizer", ["char-ngram"] + (["thai-newmm"] if has_pythainlp else []))
def test_bm25_finds_thai_passage_by_thai_keyword_query(tokenizer):
    kw = BM25Retriever(tokenizer=tokenizer)
    kw.fit(CORPUS)
    hits = kw.search("ปลูกต้นไม้", top_k=3)
    assert hits and max(hits, key=hits.get) == 1
    hits = kw.search("กองทุนรวม", top_k=3)
    assert max(hits, key=hits.get) == 3
    assert max(kw.search("quick fox", 3), key=lambda i: kw.search("quick fox", 3)[i]) == 2


def test_char_ngram_matches_thai_substring_that_simple_misses():
    simple = BM25Retriever(tokenizer="simple"); simple.fit(CORPUS)
    ngram = BM25Retriever(tokenizer="char-ngram"); ngram.fit(CORPUS)
    assert simple.search("ปลูกต้นไม้", 3) == {}                  # whole-phrase tokens never match
    assert 1 in ngram.search("ปลูกต้นไม้", 3)


def test_state_roundtrip_and_tokenizer_mismatch():
    a = BM25Retriever(tokenizer="char-ngram"); a.fit(CORPUS)
    state = a.export_state()
    b = BM25Retriever(tokenizer="char-ngram")
    assert b.load_state(state) and b.search("กองทุน", 3) == a.search("กองทุน", 3)
    assert BM25Retriever(tokenizer="simple").load_state(state) is False


def test_variants_and_params_from_settings(monkeypatch):
    for variant in ("okapi", "plus", "l"):
        kw = BM25Retriever(variant=variant, tokenizer="char-ngram"); kw.fit(CORPUS)
        assert 1 in kw.search("ปลูกต้นไม้", 3)
    monkeypatch.setattr(config, "_db_raw", lambda k: {"bm25_variant": "plus", "bm25_k1": "1.2", "bm25_b": "0.5"}.get(k))
    d = create_keyword_retriever().describe()
    assert d["params"] == {"variant": "plus", "k1": 1.2, "b": 0.5}
    with pytest.raises(ValueError):
        BM25Retriever(variant="nope")


def test_new_tokenizer_can_be_registered():
    register_tokenizer("upper-test", lambda t: t.lower().split())
    kw = BM25Retriever(tokenizer="upper-test"); kw.fit(["alpha beta", "gamma delta", "eps zeta", "eta theta"])
    assert kw.describe()["tokenizer"] == "upper-test" and 1 in kw.search("gamma", 2)


def test_unavailable_tokenizer_falls_back(monkeypatch):
    import importlib.util as iu
    real = iu.find_spec
    monkeypatch.setattr(iu, "find_spec", lambda n, *a, **k: None if n == "pythainlp" else real(n, *a, **k))
    assert get_tokenizer("thai-newmm")[0] == "char-ngram"
