"""Embedder formatting per model family (no model download: a fake model records what it is given)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bookmind import config
from bookmind.rag.embedder import SentenceTransformerEmbedder, family_for, resolve_spec
from bookmind.rag.registry import create_embedder


class FakeSTModel:
    def __init__(self, prompts=None, dim=4):
        self.prompts = prompts or {}
        self.calls = []
        self.dim = dim
        self.max_seq_length = 512

    def encode(self, texts, **kw):
        self.calls.append((list(texts), kw))
        return np.ones((len(texts), self.dim), dtype="float64")

    def get_embedding_dimension(self):
        return self.dim


@pytest.fixture(autouse=True)
def no_db(monkeypatch):
    monkeypatch.setattr(config, "_db_raw", lambda key: None)
    for v in ("EMBEDDING_QUERY_PROMPT", "EMBEDDING_DOC_PROMPT", "EMBEDDING_MODEL"):
        monkeypatch.delenv(v, raising=False)


def make(name, **model_kw):
    model = FakeSTModel(**model_kw)
    return SentenceTransformerEmbedder(name, model=model), model


def test_e5_uses_query_and_passage_prefixes():
    emb, model = make("intfloat/multilingual-e5-large")
    emb.embed_queries(["hello"])
    emb.embed_documents(["doc one"])
    assert model.calls[0][0] == ["query: hello"]
    assert model.calls[1][0] == ["passage: doc one"]
    assert "prompt_name" not in model.calls[0][1]


def test_qwen3_embedding_uses_stored_query_prompt_and_plain_documents():
    emb, model = make("Qwen/Qwen3-Embedding-0.6B", prompts={"query": "Instruct: T\nQuery:"})
    emb.embed_queries(["hello"])
    emb.embed_documents(["doc one"])
    assert model.calls[0][0] == ["hello"] and model.calls[0][1]["prompt_name"] == "query"
    assert model.calls[1][0] == ["doc one"]


def test_qwen3_embedding_falls_back_to_documented_instruct_form():
    emb, model = make("Qwen/Qwen3-Embedding-4B", prompts={})
    emb.embed_queries(["hello"])
    text = model.calls[0][0][0]
    assert text.startswith("Instruct: ") and text.endswith("\nQuery:hello")


@pytest.mark.parametrize("name", ["BAAI/bge-m3", "some-org/brand-new-embedder"])
def test_bge_m3_and_unknown_have_no_prefix(name):
    emb, model = make(name)
    emb.embed_queries(["q"])
    emb.embed_documents(["d"])
    assert model.calls[0][0] == ["q"] and model.calls[1][0] == ["d"]
    assert emb.describe()["document_format"] == "none"


def test_family_detection_is_not_fooled_by_substrings():
    assert family_for("intfloat/multilingual-e5-large").name == "e5"
    assert family_for("/models/me5-small").name == "e5"
    assert family_for("sentence-transformers/some-model-v1.5").name == "generic"
    assert family_for("Qwen/Qwen3-Embedding-8B").name == "qwen3-embedding"


def test_env_overrides_prompts(monkeypatch):
    monkeypatch.setenv("EMBEDDING_QUERY_PROMPT", "Q> ")
    monkeypatch.setenv("EMBEDDING_DOC_PROMPT", "[{text}]")
    emb, model = make("intfloat/multilingual-e5-large")
    emb.embed_queries(["x"])
    emb.embed_documents(["y"])
    assert model.calls[0][0] == ["Q> x"] and model.calls[1][0] == ["[y]"]


def test_override_none_literal_disables_prefix(monkeypatch):
    monkeypatch.setenv("EMBEDDING_QUERY_PROMPT", "none")
    emb, model = make("Qwen/Qwen3-Embedding-0.6B", prompts={"query": "x"})
    emb.embed_queries(["q"])
    assert model.calls[0][0] == ["q"] and "prompt_name" not in model.calls[0][1]


def test_output_is_float32_and_dimension_from_model():
    emb, model = make("BAAI/bge-m3", dim=7)
    out = emb.embed_documents(["a", "b"])
    assert out.dtype == np.float32 and out.shape == (2, 7) and emb.dimension == 7
    assert model.calls[0][1]["normalize_embeddings"] is True


def test_construction_does_not_load_model():
    emb = create_embedder("Qwen/Qwen3-Embedding-0.6B")
    assert emb._model is None and emb.describe()["family"] == "qwen3-embedding"


def test_defaults_are_qwen3_and_settings_override(monkeypatch):
    assert config.MODEL_EMBEDDING == "Qwen/Qwen3-Embedding-0.6B"
    assert config.MODEL_RERANKER == "Qwen/Qwen3-Reranker-0.6B"
    monkeypatch.setenv("EMBEDDING_MODEL", "from-env")
    assert config.MODEL_EMBEDDING == "from-env"
    monkeypatch.setattr(config, "_db_raw", lambda k: {"embedding_model": "from-db"}.get(k))
    assert config.MODEL_EMBEDDING == "from-db"      # DB beats env


def test_max_seq_length_is_capped_by_family():
    assert resolve_spec("intfloat/multilingual-e5-large").max_seq_length == 512
    assert resolve_spec("Qwen/Qwen3-Embedding-0.6B", max_seq_override=2048).max_seq_length == 2048


# ── Qwen3-VL-Embedding: the instruction goes in as encode(prompt=...), not as a text prefix ──
def test_qwen3_vl_embedding_gets_a_retrieval_instruction_for_queries_only():
    emb, model = make("Qwen/Qwen3-VL-Embedding-2B", prompts={"default": "Represent the user's input."})
    assert emb.spec.family == "qwen3-vl-embedding"
    emb.embed_queries(["hello"])
    emb.embed_documents(["doc one"])
    assert model.calls[0][0] == ["hello"] and model.calls[0][1]["prompt"].startswith("Retrieve relevant")
    assert model.calls[1][0] == ["doc one"] and "prompt" not in model.calls[1][1]     # the model's own default prompt applies
    assert "prompt_name" not in model.calls[0][1]
    d = emb.describe()
    assert d["family"] == "qwen3-vl-embedding" and d["query_format"].startswith("instruction:") and d["document_format"] == "none"


def test_qwen3_vl_family_is_not_confused_with_text_qwen3_embedding():
    assert family_for("Qwen/Qwen3-VL-Embedding-2B").name == "qwen3-vl-embedding"
    assert family_for("Qwen/Qwen3-Embedding-0.6B").name == "qwen3-embedding"
    assert family_for("/models/qwen3_vl_embedding_2b").name == "qwen3-vl-embedding"


def test_prompt_overrides_replace_the_vl_instruction(monkeypatch):
    monkeypatch.setenv("EMBEDDING_QUERY_PROMPT", "Q: ")
    monkeypatch.setenv("EMBEDDING_DOC_PROMPT", "D: ")
    emb, model = make("Qwen/Qwen3-VL-Embedding-2B")
    emb.embed_queries(["hello"])
    emb.embed_documents(["doc"])
    assert model.calls[0][0] == ["Q: hello"] and "prompt" not in model.calls[0][1]
    assert model.calls[1][0] == ["D: doc"] and "prompt" not in model.calls[1][1]


# ── a GPU that runs out of memory must not kill an index build ──
class OutOfMemoryError(RuntimeError):          # same class name torch.cuda.OutOfMemoryError has
    pass


class OOMModel(FakeSTModel):
    """Fails while batch_size > fits_batch (or at all while on 'cuda' when fits_batch == 0)."""
    def __init__(self, fits_batch):
        super().__init__()
        self.fits_batch, self.where, self.moved = fits_batch, "cuda", False

    def encode(self, texts, **kw):
        if self.where == "cuda" and kw.get("batch_size", 1) > self.fits_batch:
            raise OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return super().encode(texts, **kw)

    def to(self, device):
        self.where, self.moved = device, True

    def float(self):
        return self


def test_oom_halves_the_batch_until_it_fits():
    model = OOMModel(fits_batch=8)
    emb = SentenceTransformerEmbedder("some-org/m", model=model)
    emb.device = "cuda"
    out = emb.embed_documents(["a", "b", "c"], batch_size=32)
    assert out.shape == (3, 4) and not model.moved
    assert [c[1]["batch_size"] for c in model.calls] == [8]


def test_oom_at_batch_one_moves_the_model_to_the_cpu():
    model = OOMModel(fits_batch=0)
    emb = SentenceTransformerEmbedder("some-org/m", model=model)
    emb.device = "cuda"
    out = emb.embed_documents(["a", "b"], batch_size=4)
    assert out.shape == (2, 4) and model.moved and model.where == "cpu" and emb.device == "cpu"


def test_oom_on_the_cpu_is_not_swallowed():
    model = OOMModel(fits_batch=0)
    model.where = "cpu"
    model.encode = lambda texts, **kw: (_ for _ in ()).throw(OutOfMemoryError("out of memory"))
    emb = SentenceTransformerEmbedder("some-org/m", model=model)
    emb.device = "cpu"
    with pytest.raises(OutOfMemoryError):
        emb.embed_documents(["a"], batch_size=2)


def test_other_errors_are_not_treated_as_oom():
    model = FakeSTModel()
    model.encode = lambda texts, **kw: (_ for _ in ()).throw(ValueError("bad input"))
    emb = SentenceTransformerEmbedder("some-org/m", model=model)
    with pytest.raises(ValueError):
        emb.embed_queries(["x"])


def test_device_choice_uses_the_models_real_size(monkeypatch):
    import types
    from bookmind.rag import local_models
    fake_torch = types.SimpleNamespace(cuda=types.SimpleNamespace(mem_get_info=lambda: (4 * 1024 ** 3, 8 * 1024 ** 3)))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(local_models, "estimated_weights_bytes", lambda ref: 4 * 1024 ** 3)
    cfg = types.SimpleNamespace(pick_device=lambda: "cuda", RAG_DEVICE="auto")
    assert SentenceTransformerEmbedder._device_for("big/model", cfg) == "cpu"           # 4 GB model, 4 GB free
    monkeypatch.setattr(local_models, "estimated_weights_bytes", lambda ref: 1 * 1024 ** 3)
    assert SentenceTransformerEmbedder._device_for("small/model", cfg) == "cuda"
    cfg.RAG_DEVICE = "cuda"                                                              # forced: respected
    monkeypatch.setattr(local_models, "estimated_weights_bytes", lambda ref: 40 * 1024 ** 3)
    assert SentenceTransformerEmbedder._device_for("huge/model", cfg) == "cuda"
    cfg.RAG_DEVICE, cfg.pick_device = "auto", (lambda: "cpu")
    assert SentenceTransformerEmbedder._device_for("any/model", cfg) == "cpu"
