"""
Embedder slot. Built-in adapter: sentence-transformers, with query/document formatting chosen
by model family (instead of hardcoding 'query: ' / 'passage: ' everywhere).

    e5            query -> 'query: ' + text        document -> 'passage: ' + text
    qwen3-embed   query -> model prompt 'query'    document -> plain
                  (== 'Instruct: <task>\\nQuery:<text>' as on the model card)
    bge-m3        no prefix
    unknown       no prefix

Overrides (config / DB): EMBEDDING_QUERY_PROMPT / EMBEDDING_DOC_PROMPT
(embedding_query_prompt / embedding_doc_prompt). A value is a literal prefix, or a template
containing '{text}'; '\\n' is a newline; 'none' means explicitly no prefix.
Add a new family with register_embedding_family(); a model of an unknown family still works
(no prefix) just by naming it in config.
"""
from __future__ import annotations

import logging
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from core.retrieval.registry import register_embedder

QUERY_CACHE_MAX = 256   # คำค้นที่จำเวกเตอร์ไว้ (≈ 256 × dim × 4 ไบต์ — เล็กมาก)

log = logging.getLogger(__name__)

QWEN3_DEFAULT_TASK = "Given a web search query, retrieve relevant passages that answer the query"


@dataclass(frozen=True)
class EmbeddingFamily:
    name: str
    match: Callable[[str], bool]            # receives the lowercased model name / path
    query_prefix: str = ""
    doc_prefix: str = ""
    query_prompt_name: Optional[str] = None  # use the model's own stored prompt (sentence-transformers)
    query_task: Optional[str] = None         # fallback 'Instruct: {task}\nQuery:{q}' when the model has no stored prompt
    max_seq_length: int = 1024               # cap; chunks are short, this bounds VRAM/latency


_FAMILIES: List[EmbeddingFamily] = [
    EmbeddingFamily("generic", lambda n: True),
    EmbeddingFamily("bge-m3", lambda n: "bge-m3" in n),
    EmbeddingFamily("e5", lambda n: re.search(r"(^|[^a-z0-9])m?e5([^a-z0-9]|$)", n) is not None,
                    query_prefix="query: ", doc_prefix="passage: ", max_seq_length=512),
    EmbeddingFamily("qwen3-embedding", lambda n: "qwen3-embedding" in n or "qwen3_embedding" in n,
                    query_prompt_name="query", query_task=QWEN3_DEFAULT_TASK),
]


def register_embedding_family(family: EmbeddingFamily):
    """Later registrations take precedence over earlier ones."""
    _FAMILIES.append(family)


def family_for(model_name: str) -> EmbeddingFamily:
    low = model_name.lower()
    for fam in reversed(_FAMILIES):
        if fam.match(low):
            return fam
    return _FAMILIES[0]


@dataclass
class EmbeddingSpec:
    family: str
    query_prefix: str = ""
    doc_prefix: str = ""
    query_prompt_name: Optional[str] = None
    query_task: Optional[str] = None
    max_seq_length: int = 1024
    query_template: Optional[str] = None     # set when an override contains '{text}'
    doc_template: Optional[str] = None

    @property
    def document_format(self) -> str:
        if self.doc_template:
            return f"template:{self.doc_template!r}"
        return f"prefix:{self.doc_prefix!r}" if self.doc_prefix else "none"

    @property
    def query_format(self) -> str:
        if self.query_template:
            return f"template:{self.query_template!r}"
        if self.query_prefix:
            return f"prefix:{self.query_prefix!r}"
        if self.query_prompt_name:
            return f"prompt_name:{self.query_prompt_name}"
        return "none"


def resolve_spec(model_name: str, query_override: Optional[str] = None, doc_override: Optional[str] = None,
                 max_seq_override: Optional[int] = None) -> EmbeddingSpec:
    fam = family_for(model_name)
    spec = EmbeddingSpec(fam.name, fam.query_prefix, fam.doc_prefix, fam.query_prompt_name,
                         fam.query_task, max_seq_override or fam.max_seq_length)
    if query_override is not None:
        spec.query_prompt_name = spec.query_task = None
        if "{text}" in query_override:
            spec.query_template, spec.query_prefix = query_override, ""
        else:
            spec.query_prefix = query_override
    if doc_override is not None:
        if "{text}" in doc_override:
            spec.doc_template, spec.doc_prefix = doc_override, ""
        else:
            spec.doc_prefix = doc_override
    return spec


def _apply(texts: List[str], prefix: str, template: Optional[str]) -> List[str]:
    if template:
        return [template.replace("{text}", t) for t in texts]
    return [prefix + t for t in texts] if prefix else list(texts)


class SentenceTransformerEmbedder:
    """Cheap to construct; the model is loaded on first use. `model=` injects a ready model (tests)."""

    def __init__(self, model_name: str = None, model: Any = None):
        import config
        self.name = model_name or config.MODEL_EMBEDDING
        self.spec = resolve_spec(self.name, config.EMBEDDING_QUERY_PROMPT, config.EMBEDDING_DOC_PROMPT,
                                 config.EMBEDDING_MAX_SEQ_LENGTH)
        self._batch_size = int(config.BATCH_SIZE)
        self._model = model
        self._dim: Optional[int] = None
        self.device: Optional[str] = None
        self._qcache: "OrderedDict[str, np.ndarray]" = OrderedDict()
        self._qlock = threading.Lock()

    # ── interface ──────────────────────────────
    def describe(self) -> Dict[str, Any]:
        return {"model": self.name, "family": self.spec.family,
                "document_format": self.spec.document_format, "query_format": self.spec.query_format}

    @property
    def dimension(self) -> int:
        if self._dim is None:
            m = self._load()
            getter = getattr(m, "get_embedding_dimension", None) or m.get_sentence_embedding_dimension
            self._dim = int(getter())
        return self._dim

    def embed_queries(self, texts: List[str]) -> np.ndarray:
        """เวกเตอร์ของคำค้น — จำคำที่เคยฝังแล้ว (agent ค้นคำเดิม/คำซ้ำข้ามคำถามบ่อย; อินสแตนซ์ผูกกับโมเดลเดียว เปลี่ยนโมเดลแคชหายเอง)"""
        texts = list(texts)
        with self._qlock:
            got = {t: self._qcache[t] for t in dict.fromkeys(texts) if t in self._qcache}
        missing = [t for t in dict.fromkeys(texts) if t not in got]
        if missing:
            fresh = self._embed_queries_uncached(missing)
            with self._qlock:
                for t, v in zip(missing, fresh):
                    got[t] = v
                    self._qcache[t] = v
                    self._qcache.move_to_end(t)
                while len(self._qcache) > QUERY_CACHE_MAX:
                    self._qcache.popitem(last=False)
        return np.ascontiguousarray(np.stack([got[t] for t in texts]).astype("float32")) if texts else np.zeros((0, 0), "float32")

    def _embed_queries_uncached(self, texts: List[str]) -> np.ndarray:
        m = self._load()
        s = self.spec
        kwargs: Dict[str, Any] = {}
        if s.query_template is None and not s.query_prefix and s.query_prompt_name:
            stored = getattr(m, "prompts", None) or {}
            if s.query_prompt_name in stored:
                kwargs["prompt_name"] = s.query_prompt_name
            elif s.query_task:                       # documented form from the model card
                texts = [f"Instruct: {s.query_task}\nQuery:{t}" for t in texts]
        else:
            texts = _apply(texts, s.query_prefix, s.query_template)
        return self._encode(m, texts, batch_size=self._batch_size, **kwargs)

    def embed_documents(self, texts: List[str], batch_size: Optional[int] = None,
                        show_progress: bool = False) -> np.ndarray:
        m = self._load()
        texts = _apply(texts, self.spec.doc_prefix, self.spec.doc_template)
        return self._encode(m, texts, batch_size=batch_size or self._batch_size, show_progress_bar=show_progress)

    # ── internals ──────────────────────────────
    @staticmethod
    def _encode(model, texts, **kwargs) -> np.ndarray:
        out = model.encode(list(texts), normalize_embeddings=True, convert_to_numpy=True, **kwargs)
        return np.ascontiguousarray(np.asarray(out, dtype="float32"))

    def _load(self):
        if self._model is not None:
            return self._model
        import torch
        from sentence_transformers import SentenceTransformer
        import config

        path = config.resolve_model_path(self.name)
        device = config.pick_device()
        while True:
            dtype = torch.float16 if device == "cuda" else torch.float32
            try:
                model = SentenceTransformer(path, device=device, model_kwargs={"dtype": dtype})
                break
            except torch.cuda.OutOfMemoryError:
                if device == "cpu":
                    raise
                log.warning("embedding model '%s' does not fit on the GPU; using CPU", self.name)
                torch.cuda.empty_cache()
                device = "cpu"
        native = getattr(model, "max_seq_length", None) or self.spec.max_seq_length
        model.max_seq_length = min(native, self.spec.max_seq_length) if not config.EMBEDDING_MAX_SEQ_LENGTH \
            else self.spec.max_seq_length
        self.device = device
        self._model = model
        log.info("embedding model '%s' loaded on %s (family=%s, max_seq_length=%s)",
                 self.name, device, self.spec.family, model.max_seq_length)
        return model


register_embedder("sentence-transformers", SentenceTransformerEmbedder)
