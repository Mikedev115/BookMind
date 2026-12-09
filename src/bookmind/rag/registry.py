"""
Tiny registry for the RAG slots. Adapters register themselves; callers ask by configured name.

    register_embedder(name, factory, matches=None)
    register_reranker(name, factory, matches=None)
        Selected by the *model name*: the most recently registered adapter whose
        matches(model_name) is true wins. The built-in generic adapter (sentence-transformers /
        CrossEncoder) matches everything, so any compatible model works by name alone.
        factory(model_name) -> object implementing the interface (cheap to construct).
    register_keyword_retriever(name, factory)   # by exact name, factory() -> KeywordRetriever
    register_tokenizer(name, fn)                # by exact name, fn(text) -> list[str]

Example of adding a new model family later:

    from bookmind.rag.registry import register_reranker
    register_reranker("my-llm-yesno", MyReranker, matches=lambda n: "my-reranker" in n.lower())
"""
from __future__ import annotations

import importlib
import importlib.util
import logging
from typing import Callable, Dict, List, Optional, Tuple

log = logging.getLogger(__name__)
_Matcher = Callable[[str], bool]

_embedders: List[Tuple[str, _Matcher, Callable]] = []
_rerankers: List[Tuple[str, _Matcher, Callable]] = []
_keyword: Dict[str, Callable] = {}
_tokenizers: Dict[str, Callable] = {}
_tokenizer_requires: Dict[str, Tuple[str, Optional[str]]] = {}

_BUILTIN_MODULES = (
    "bookmind.rag.tokenizer",
    "bookmind.rag.embedder",
    "bookmind.rag.reranker",
    "bookmind.rag.keyword",
)
_loaded = False


def _ensure_builtins():
    global _loaded
    if not _loaded:
        _loaded = True
        for m in _BUILTIN_MODULES:
            importlib.import_module(m)   # each module registers itself on import (no weights loaded)


def register_embedder(name: str, factory: Callable, matches: Optional[_Matcher] = None):
    _embedders.append((name, matches or (lambda _n: True), factory))


def register_reranker(name: str, factory: Callable, matches: Optional[_Matcher] = None):
    _rerankers.append((name, matches or (lambda _n: True), factory))


def register_keyword_retriever(name: str, factory: Callable):
    _keyword[name.lower()] = factory


def register_tokenizer(name: str, fn: Callable[[str], List[str]],
                       requires: Optional[str] = None, fallback: Optional[str] = None):
    """requires: optional importable module name; when missing, `fallback` (another tokenizer) is used."""
    _tokenizers[name.lower()] = fn
    if requires:
        _tokenizer_requires[name.lower()] = (requires, fallback)


def _pick(table, model_name: str):
    for name, matches, factory in reversed(table):
        try:
            if matches(model_name):
                return name, factory
        except Exception:
            continue
    raise LookupError(f"no adapter registered for model '{model_name}'")


def create_embedder(model_name: str = None):
    _ensure_builtins()
    from bookmind import config
    model_name = model_name or config.MODEL_EMBEDDING
    return _pick(_embedders, model_name)[1](model_name)


def create_reranker(model_name: str = None):
    _ensure_builtins()
    from bookmind import config
    model_name = model_name or config.MODEL_RERANKER
    return _pick(_rerankers, model_name)[1](model_name)


def create_keyword_retriever(name: str = None):
    _ensure_builtins()
    from bookmind import config
    name = (name or config.KEYWORD_RETRIEVER).lower()
    if name not in _keyword:
        raise LookupError(f"unknown keyword retriever '{name}' (registered: {sorted(_keyword)})")
    return _keyword[name]()


def get_tokenizer(name: str = None):
    """Returns (resolved_name, fn). Unavailable optional tokenizers fall back (see tokenizer.py)."""
    _ensure_builtins()
    from bookmind import config
    name = (name or config.KEYWORD_TOKENIZER).lower()
    if name not in _tokenizers:
        raise LookupError(f"unknown tokenizer '{name}' (registered: {sorted(_tokenizers)})")
    if name in _tokenizer_requires:
        module, fallback = _tokenizer_requires[name]
        if importlib.util.find_spec(module) is None and fallback:
            log.warning("tokenizer '%s' needs '%s' which is not installed; using '%s'", name, module, fallback)
            return get_tokenizer(fallback)
    return name, _tokenizers[name]


def available(slot: str) -> List[str]:
    _ensure_builtins()
    return sorted({"embedder": [n for n, _, _ in _embedders],
                   "reranker": [n for n, _, _ in _rerankers],
                   "keyword_retriever": list(_keyword),
                   "tokenizer": list(_tokenizers)}[slot])
