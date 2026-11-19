"""
Tokenizers for the keyword (BM25) slot. The SAME tokenizer must be used for documents and
queries; its name is recorded in the index meta (a change triggers a cheap BM25 rebuild).

    thai-newmm   pythainlp newmm dictionary word segmentation (+ English words). Default when
                 pythainlp is installed; falls back to char-ngram otherwise.
    char-ngram   dependency-free. ASCII words kept whole; every other run of letters (Thai,
                 CJK, ...) becomes overlapping character 3-grams. Works for any language.
    simple       split on non-alphanumerics, lowercase. Does NOT segment Thai (a Thai phrase
                 stays one token). Kept for comparison / legacy.

Common clean-up: lowercase, drop tokens without letters/digits, drop 1-char tokens and a
small stopword list (English built-in; Thai from pythainlp when available).
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import List

from core.retrieval.registry import register_tokenizer

# letters/digits plus combining marks (Thai vowel/tone marks are category Mn, which \w misses)
_RUN = re.compile(r"[\ẁ-ͯัิ-ฺ็-๎ऀ-෿]+", re.UNICODE)
_ASCII_WORD = re.compile(r"[a-z0-9]+")
_HAS_ALNUM = re.compile(r"[^\W_]", re.UNICODE)

_EN_STOP = frozenset(
    "a an and are as at be by for from has have he her his i in is it its of on or she that the their "
    "them they this to was we were what when where which who will with you your do does did not no".split()
)


@lru_cache(maxsize=1)
def _thai_stop() -> frozenset:
    try:
        from pythainlp.corpus import thai_stopwords
        return frozenset(thai_stopwords())
    except Exception:
        return frozenset()


def _clean(tokens) -> List[str]:
    stop_th = _thai_stop()
    out = []
    for t in tokens:
        t = t.strip().lower()
        if len(t) < 2 or not _HAS_ALNUM.search(t):
            continue
        if t in _EN_STOP or t in stop_th:
            continue
        out.append(t)
    return out


def tokenize_simple(text: str) -> List[str]:
    return _clean(_RUN.findall((text or "").lower()))


def tokenize_char_ngram(text: str, n: int = 3) -> List[str]:
    out: List[str] = []
    for run in _RUN.findall((text or "").lower()):
        if run.isascii():
            out.append(run)
        elif len(run) <= n:
            out.append(run)
        else:
            out.extend(run[i:i + n] for i in range(len(run) - n + 1))
    return _clean(out)


def tokenize_thai_newmm(text: str) -> List[str]:
    from pythainlp.tokenize import word_tokenize
    toks: List[str] = []
    for t in word_tokenize((text or "").lower(), engine="newmm", keep_whitespace=False):
        toks.extend(_ASCII_WORD.findall(t) if t.isascii() else [t])   # split 'retrieval-augmented'
    return _clean(toks)


register_tokenizer("simple", tokenize_simple)
register_tokenizer("char-ngram", tokenize_char_ngram)
register_tokenizer("thai-newmm", tokenize_thai_newmm, requires="pythainlp", fallback="char-ngram")


def tokenize_thai(text: str) -> List[str]:
    """Legacy name: tokenize with the currently configured keyword tokenizer."""
    from core.retrieval.registry import get_tokenizer
    return get_tokenizer()[1](text)
