"""
Embedder slot. Built-in adapter: sentence-transformers, with query/document formatting chosen
by model family (instead of hardcoding 'query: ' / 'passage: ' everywhere).

    e5            query -> 'query: ' + text        document -> 'passage: ' + text
    qwen3-embed   query -> model prompt 'query'    document -> plain
                  (== 'Instruct: <task>\\nQuery:<text>' as on the model card)
    qwen3-vl-embedding   the model wraps every input in a system-prompt instruction itself
                  (sentence-transformers `prompt=`); queries get a retrieval instruction, documents the default one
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

from bookmind.rag.registry import register_embedder

QUERY_CACHE_MAX = 256   # คำค้นที่จำเวกเตอร์ไว้ (≈ 256 × dim × 4 ไบต์ — เล็กมาก)

log = logging.getLogger(__name__)

QWEN3_DEFAULT_TASK = "Given a web search query, retrieve relevant passages that answer the query"
QWEN3_VL_QUERY_INSTRUCTION = "Retrieve relevant documents for the query."   # the model card's own example


@dataclass(frozen=True)
class EmbeddingFamily:
    name: str
    match: Callable[[str], bool]            # receives the lowercased model name / path
    query_prefix: str = ""
    doc_prefix: str = ""
    query_prompt_name: Optional[str] = None  # use the model's own stored prompt (sentence-transformers)
    query_task: Optional[str] = None         # fallback 'Instruct: {task}\nQuery:{q}' when the model has no stored prompt
    max_seq_length: int = 1024               # cap; chunks are short, this bounds VRAM/latency
    query_instruction: Optional[str] = None  # passed as encode(prompt=...): models that take the instruction as a system prompt
    doc_instruction: Optional[str] = None    # (None = the model's own default prompt, if it has one)


_FAMILIES: List[EmbeddingFamily] = [
    EmbeddingFamily("generic", lambda n: True),
    EmbeddingFamily("bge-m3", lambda n: "bge-m3" in n),
    EmbeddingFamily("e5", lambda n: re.search(r"(^|[^a-z0-9])m?e5([^a-z0-9]|$)", n) is not None,
                    query_prefix="query: ", doc_prefix="passage: ", max_seq_length=512),
    EmbeddingFamily("qwen3-embedding", lambda n: "qwen3-embedding" in n or "qwen3_embedding" in n,
                    query_prompt_name="query", query_task=QWEN3_DEFAULT_TASK),
    EmbeddingFamily("qwen3-vl-embedding", lambda n: "qwen3-vl-embedding" in n or "qwen3_vl_embedding" in n,
                    query_instruction=QWEN3_VL_QUERY_INSTRUCTION),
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
    query_instruction: Optional[str] = None
    doc_instruction: Optional[str] = None

    @property
    def document_format(self) -> str:
        if self.doc_template:
            return f"template:{self.doc_template!r}"
        if self.doc_instruction:
            return f"instruction:{self.doc_instruction!r}"
        return f"prefix:{self.doc_prefix!r}" if self.doc_prefix else "none"

    @property
    def query_format(self) -> str:
        if self.query_template:
            return f"template:{self.query_template!r}"
        if self.query_prefix:
            return f"prefix:{self.query_prefix!r}"
        if self.query_instruction:
            return f"instruction:{self.query_instruction!r}"
        if self.query_prompt_name:
            return f"prompt_name:{self.query_prompt_name}"
        return "none"


def resolve_spec(model_name: str, query_override: Optional[str] = None, doc_override: Optional[str] = None,
                 max_seq_override: Optional[int] = None) -> EmbeddingSpec:
    fam = family_for(model_name)
    spec = EmbeddingSpec(fam.name, fam.query_prefix, fam.doc_prefix, fam.query_prompt_name,
                         fam.query_task, max_seq_override or fam.max_seq_length,
                         query_instruction=fam.query_instruction, doc_instruction=fam.doc_instruction)
    if query_override is not None:
        spec.query_prompt_name = spec.query_task = spec.query_instruction = None
        if "{text}" in query_override:
            spec.query_template, spec.query_prefix = query_override, ""
        else:
            spec.query_prefix = query_override
    if doc_override is not None:
        spec.doc_instruction = None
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
        from bookmind import config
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
        if s.query_template is None and not s.query_prefix and s.query_instruction:
            kwargs["prompt"] = s.query_instruction
        elif s.query_template is None and not s.query_prefix and s.query_prompt_name:
            stored = getattr(m, "prompts", None) or {}
            if s.query_prompt_name in stored:
                kwargs["prompt_name"] = s.query_prompt_name
            elif s.query_task:                       # documented form from the model card
                texts = [f"Instruct: {s.query_task}\nQuery:{t}" for t in texts]
        else:
            texts = _apply(texts, s.query_prefix, s.query_template)
        return self._encode_safely(m, texts, batch_size=self._batch_size, **kwargs)

    def embed_documents(self, texts: List[str], batch_size: Optional[int] = None,
                        show_progress: bool = False) -> np.ndarray:
        m = self._load()
        texts = _apply(texts, self.spec.doc_prefix, self.spec.doc_template)
        kwargs: Dict[str, Any] = {}
        if self.spec.doc_instruction and not self.spec.doc_template and not self.spec.doc_prefix:
            kwargs["prompt"] = self.spec.doc_instruction
        return self._encode_safely(m, texts, batch_size=batch_size or self._batch_size, show_progress_bar=show_progress, **kwargs)

    # ── internals ──────────────────────────────
    @staticmethod
    def _encode(model, texts, **kwargs) -> np.ndarray:
        out = model.encode(list(texts), normalize_embeddings=True, convert_to_numpy=True, **kwargs)
        return np.ascontiguousarray(np.asarray(out, dtype="float32"))

    @staticmethod
    def _is_oom(exc: BaseException) -> bool:
        return type(exc).__name__ == "OutOfMemoryError" or "out of memory" in str(exc).lower()

    def _encode_safely(self, model, texts, **kwargs) -> np.ndarray:
        """
        encode(), but a GPU that runs out of memory mid-way does not kill an index build: retry with half the
        batch, and once the batch is 1 move the model to the CPU and start again. The vectors are the same
        either way (up to float precision), so mixing is harmless.
        """
        batch = int(kwargs.pop("batch_size", None) or self._batch_size)
        first = batch
        while True:
            try:
                return self._encode(model, texts, batch_size=batch, **kwargs)
            except Exception as e:
                if not self._is_oom(e):
                    raise
                self._free_gpu_cache()
                if batch > 1:
                    batch = max(1, batch // 2)
                    log.warning("embedding ran out of GPU memory; retrying with batch_size=%d", batch)
                elif self.device not in (None, "cpu"):
                    log.warning("embedding still out of GPU memory at batch_size=1; moving '%s' to the CPU", self.name)
                    self._move_to_cpu(model)
                    batch = first
                else:
                    raise

    @staticmethod
    def _free_gpu_cache():
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _move_to_cpu(self, model):
        model.to("cpu")
        if hasattr(model, "float"):
            model.float()               # half precision is slow/unsupported for many CPU ops
        self._free_gpu_cache()
        self.device = "cpu"

    @staticmethod
    def _device_for(path: str, config) -> str:
        """config.pick_device() only asks for a little free VRAM; a model that is bigger than what is free
        (e.g. a 4 GB model on a shared 8 GB laptop GPU) would fail later, so check its real size first.
        A forced device ('cuda') is respected."""
        device = config.pick_device()
        if device != "cuda" or config.RAG_DEVICE == "cuda":
            return device
        try:
            import torch
            from bookmind.rag.local_models import estimated_weights_bytes
            size = estimated_weights_bytes(path)
            if size:
                free, _total = torch.cuda.mem_get_info()
                need = int(size * 1.25) + 512 * 1024 ** 2          # weights + activations/context headroom
                if free < need:
                    log.warning("embedding model needs ~%.1f GB of VRAM but only %.1f GB is free: using the CPU "
                                "(set RAG_DEVICE=cuda to force the GPU)", need / 1024 ** 3, free / 1024 ** 3)
                    return "cpu"
        except Exception as e:                                       # an estimate must never block loading
            log.debug("VRAM estimate skipped: %s", e)
        return device

    def _load(self):
        if self._model is not None:
            return self._model
        import torch
        from sentence_transformers import SentenceTransformer
        from bookmind import config

        path = config.resolve_model_path(self.name)
        device = self._device_for(path, config)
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
