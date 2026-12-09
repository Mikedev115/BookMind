"""
Settings -> โมเดล RAG must show the model that is REALLY in use (db > env > default) and the models
installed on this machine, instead of an empty box when nothing was saved.

Run:  .venv/bin/python -m pytest tests/test_rag_models_api.py -q
"""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from bookmind import config
from bookmind.api.routes import rag_models
from bookmind.rag import local_models
from bookmind.rag.index_meta import IndexPaths


def make_hf_model(cache, org_name, files=("config.json",), blob=b"x" * 2048):
    d = cache / f"models--{org_name.replace('/', '--')}"
    snap = d / "snapshots" / "rev1"
    (d / "blobs").mkdir(parents=True)
    snap.mkdir(parents=True)
    (d / "blobs" / "blob1").write_bytes(blob)
    for f in files:
        os.symlink(d / "blobs" / "blob1", snap / f)
    return d


@pytest.fixture
def env(tmp_path, monkeypatch):
    saved = {}
    monkeypatch.setattr(config, "_db_raw", lambda k: saved.get(k))
    for v in ("EMBEDDING_MODEL", "RERANKER_MODEL", "RAG_DEVICE", "RAG_MODELS_DIR", "HF_HOME"):
        monkeypatch.delenv(v, raising=False)
    cache = tmp_path / "hub"
    cache.mkdir()
    monkeypatch.setenv("HF_HUB_CACHE", str(cache))
    monkeypatch.setattr(config, "STORAGE_DIR", str(tmp_path / "storage"))
    app = FastAPI()
    app.include_router(rag_models.router)
    return type("Env", (), {"saved": saved, "cache": cache, "root": tmp_path, "client": TestClient(app),
                            "monkeypatch": monkeypatch})


def test_source_is_db_then_env_then_default(env):
    assert config.resolve_managed_with_source("MODEL_EMBEDDING") == ("Qwen/Qwen3-Embedding-0.6B", "default")
    env.monkeypatch.setenv("EMBEDDING_MODEL", "org/from-env")
    assert config.resolve_managed_with_source("MODEL_EMBEDDING") == ("org/from-env", "env")
    env.saved["embedding_model"] = "org/from-db"
    assert config.resolve_managed_with_source("MODEL_EMBEDDING") == ("org/from-db", "db")
    env.saved["embedding_model"] = "   "                       # a blank saved value counts as unset
    assert config.resolve_managed_with_source("MODEL_EMBEDDING")[1] == "env"
    assert config.MODEL_EMBEDDING == "org/from-env"           # the plain accessor still agrees


def test_scan_finds_only_usable_models_and_classifies(env):
    make_hf_model(env.cache, "Qwen/Qwen3-Embedding-0.6B")
    make_hf_model(env.cache, "Qwen/Qwen3-Reranker-0.6B", blob=b"y" * 4096)
    make_hf_model(env.cache, "org/some-llm")
    (env.cache / "models--org--half-downloaded" / "blobs").mkdir(parents=True)            # no snapshot yet
    (env.cache / "datasets--org--data" / "snapshots" / "r").mkdir(parents=True)            # not a model
    found = {m["id"]: m for m in local_models.scan_local_models()}
    assert set(found) == {"Qwen/Qwen3-Embedding-0.6B", "Qwen/Qwen3-Reranker-0.6B", "org/some-llm"}
    assert found["Qwen/Qwen3-Embedding-0.6B"]["kind"] == "embedding"
    assert found["Qwen/Qwen3-Reranker-0.6B"]["kind"] == "reranker" and found["Qwen/Qwen3-Reranker-0.6B"]["size_bytes"] == 4096
    assert found["org/some-llm"]["kind"] == "other"
    order = [m["id"] for m in local_models.scan_local_models()]
    assert order.index("Qwen/Qwen3-Embedding-0.6B") < order.index("Qwen/Qwen3-Reranker-0.6B") < order.index("org/some-llm")


def test_scan_includes_rag_models_dir_and_survives_missing_folders(env):
    root = env.root / "models"
    (root / "my-e5").mkdir(parents=True)
    (root / "my-e5" / "config.json").write_text("{}")
    (root / "not-a-model").mkdir()
    env.monkeypatch.setenv("RAG_MODELS_DIR", str(root))
    assert [(m["id"], m["origin"]) for m in local_models.scan_local_models()] == [("my-e5", "models-dir")]
    env.monkeypatch.setenv("RAG_MODELS_DIR", str(env.root / "missing"))
    env.monkeypatch.setenv("HF_HUB_CACHE", str(env.root / "also-missing"))
    assert local_models.scan_local_models() == []


def test_hf_cache_location_follows_env(env):
    env.monkeypatch.delenv("HF_HUB_CACHE")
    env.monkeypatch.setenv("HF_HOME", "/data/hf")
    assert local_models.hf_cache_dir() == os.path.join("/data/hf", "hub")
    env.monkeypatch.setenv("HF_HUB_CACHE", "/x/cache")
    assert local_models.hf_cache_dir() == "/x/cache"


def test_api_reports_what_is_really_used_and_what_is_installed(env):
    make_hf_model(env.cache, "Qwen/Qwen3-Embedding-0.6B")
    make_hf_model(env.cache, "intfloat/multilingual-e5-large")
    r = env.client.get("/api/rag-models").json()
    assert r["embedding"] == {"model": "Qwen/Qwen3-Embedding-0.6B", "source": "default", "installed": True}
    assert r["reranker"]["source"] == "default" and r["reranker"]["installed"] is False     # not downloaded here
    assert r["device"] == {"value": "auto", "source": "default"}
    assert r["index"] is None and r["index_matches_embedding"] is True
    assert {m["id"] for m in r["local_models"]} == {"Qwen/Qwen3-Embedding-0.6B", "intfloat/multilingual-e5-large"}
    assert all("path" not in m for m in r["local_models"])                                  # no filesystem layout over HTTP

    env.saved["embedding_model"] = "intfloat/multilingual-e5-large"
    r = env.client.get("/api/rag-models").json()
    assert r["embedding"]["model"] == "intfloat/multilingual-e5-large" and r["embedding"]["source"] == "db"


def test_api_flags_an_index_built_with_another_embedding_model(env):
    paths = IndexPaths(config.STORAGE_DIR, config.INDEX_NAME)
    os.makedirs(paths.storage_dir)
    with open(paths.store, "w") as f:
        json.dump({"kind": "qdrant", "collection": "other_model_1024", "dimension": 1024}, f)
    with open(paths.meta, "w") as f:
        json.dump({"embedding": {"model": "intfloat/multilingual-e5-large", "dimension": 1024}, "chunks": 9}, f)
    r = env.client.get("/api/rag-models").json()
    assert r["index"] == {"embedding_model": "intfloat/multilingual-e5-large", "dimension": 1024, "chunks": 9}
    assert r["index_matches_embedding"] is False
    env.saved["embedding_model"] = "intfloat/multilingual-e5-large"
    assert env.client.get("/api/rag-models").json()["index_matches_embedding"] is True
