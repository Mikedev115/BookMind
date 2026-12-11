"""
Tokenizers for the keyword (BM25) slot. The SAME tokenizer must be used for documents and
queries; its name is recorded in the index meta (a change triggers a cheap BM25 rebuild).

    auto         Default. One tokenizer for a mixed-language corpus: the text is split into
                 script runs and each run is segmented the way that script needs. Thai ->
                 pythainlp newmm (3-grams of the run when pythainlp cannot be imported, so this
                 tokenizer always works), CJK -> overlapping character 3-grams, Latin/ASCII ->
                 whole lowercased words, any other script -> the whole word. Registered without
                 `requires`: pythainlp is imported per call, never at import time.
    thai-newmm   pythainlp newmm dictionary word segmentation (+ English words). Thai and
                 English only: CJK runs are mangled. Falls back to char-ngram when pythainlp
                 is not installed.
    char-ngram   dependency-free. ASCII words kept whole; every other run of letters (Thai,
                 CJK, ...) becomes overlapping character 3-grams. Works for any language.
    simple       split on non-alphanumerics, lowercase. Does NOT segment Thai (a Thai phrase
                 stays one token). Kept for comparison / legacy.

Common clean-up: lowercase, drop tokens without letters/digits, drop 1-char tokens and a
small stopword list (English built-in; Thai from pythainlp when available).
"""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from typing import List

from bookmind.rag.registry import register_tokenizer

# letters/digits plus combining marks (Thai vowel/tone marks are category Mn, which \w misses)
_RUN = re.compile(r"[\ẁ-ͯัิ-ฺ็-๎ऀ-෿]+", re.UNICODE)
_ASCII_WORD = re.compile(r"[a-z0-9]+")
_HAS_ALNUM = re.compile(r"[^\W_]", re.UNICODE)
_WORD = re.compile(r"[^\W_]+", re.UNICODE)          # run of letters/digits (keeps 'é', drops '_')

# Script ranges used by tokenize_auto. A script that matches none of them is still kept (as an
# "other" run), so no language is silently dropped from the index.
_THAI_RANGE = (0x0E00, 0x0E7F)                        # Thai letters, vowels and tone marks
_LATIN_RANGES = ((0x00C0, 0x024F), (0x1E00, 0x1EFF))  # Latin-1 letters, Extended-A/B/Additional
_CJK_RANGES = (
    (0x3040, 0x309F),     # Hiragana
    (0x30A0, 0x30FF),     # Katakana
    (0x31F0, 0x31FF),     # Katakana phonetic extensions
    (0x3400, 0x4DBF),     # Han, Extension A
    (0x4E00, 0x9FFF),     # Han, Unified Ideographs
    (0xF900, 0xFAFF),     # Han, Compatibility Ideographs
    (0xAC00, 0xD7AF),     # Hangul syllables
    (0x20000, 0x2FA1F),   # Han, Extensions B-F + Compatibility Supplement
    (0x30000, 0x3134F),   # Han, Extensions G-H
)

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


# ── auto: script-aware tokenization for a mixed-language corpus ──────────────
_AUTO_N = 3


def _script_of(ch: str) -> str:
    """'thai' | 'cjk' | 'latin' | 'other' for a letter or mark, '' for a separator."""
    o = ord(ch)
    if _THAI_RANGE[0] <= o <= _THAI_RANGE[1]:
        return "thai"                                  # incl. Thai vowel/tone marks (U+0E31 ...)
    for lo, hi in _CJK_RANGES:
        if lo <= o <= hi:
            return "cjk"
    if ch.isalnum():
        if ch.isascii() or any(lo <= o <= hi for lo, hi in _LATIN_RANGES):
            return "latin"
        return "other"
    return "other" if unicodedata.category(ch).startswith("M") else ""


def _script_runs(text: str):
    """[(script, run)] in text order; a separator (space, punctuation) ends the run."""
    runs, buf, cur = [], [], ""
    for ch in text:
        kind = _script_of(ch)
        if kind != cur:
            if buf:
                runs.append((cur, "".join(buf)))
            buf, cur = [], kind
        if kind:
            buf.append(ch)
    if buf:
        runs.append((cur, "".join(buf)))
    return runs


def _char_ngrams(run: str, n: int = _AUTO_N) -> List[str]:
    """Overlapping character n-grams; a run shorter than n stays whole."""
    return [run] if len(run) <= n else [run[i:i + n] for i in range(len(run) - n + 1)]


def _thai_words(run: str) -> List[str]:
    """newmm dictionary segmentation when pythainlp is importable right now, else 3-grams.

    The import is attempted per call and its failure is not fatal: a missing pythainlp must make
    the keyword index coarser, never break indexing or search.
    """
    try:
        from pythainlp.tokenize import word_tokenize
        words = word_tokenize(run, engine="newmm", keep_whitespace=False)
    except Exception:
        return _char_ngrams(run)
    words = [w.strip() for w in words if w and w.strip()]
    return words or _char_ngrams(run)


def tokenize_auto(text: str) -> List[str]:
    """One tokenizer for every language: per-script segmentation, then the common clean-up.

    Thai runs become dictionary words (3-grams without pythainlp), CJK runs overlapping
    character 3-grams, Latin/ASCII runs whole lowercased words; other scripts stay whole words.
    Documents and queries go through this same function, which is what BM25 requires.
    """
    out: List[str] = []
    for kind, run in _script_runs((text or "").lower()):
        if kind == "thai":
            out.extend(_thai_words(run))
        elif kind == "cjk":
            out.extend(_char_ngrams(run))
        elif kind == "latin":
            out.extend(_ASCII_WORD.findall(run) if run.isascii() else _WORD.findall(run))
        else:                                          # a script we cannot segment: keep the word
            out.append(run)
    return _clean(out)


register_tokenizer("auto", tokenize_auto)             # no `requires`: always available
register_tokenizer("simple", tokenize_simple)
register_tokenizer("char-ngram", tokenize_char_ngram)
register_tokenizer("thai-newmm", tokenize_thai_newmm, requires="pythainlp", fallback="char-ngram")


def tokenize_thai(text: str) -> List[str]:
    """Legacy name: tokenize with the currently configured keyword tokenizer."""
    from bookmind.rag.registry import get_tokenizer
    return get_tokenizer()[1](text)
