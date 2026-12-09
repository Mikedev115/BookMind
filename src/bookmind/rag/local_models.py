"""
Models installed on this machine, so Settings can show what can be used without typing an id.

Two places are scanned:
  • the Hugging Face cache  (HF_HUB_CACHE, else HF_HOME/hub, else ~/.cache/huggingface/hub)
    -> folders named models--<org>--<name> that hold a downloaded snapshot
  • RAG_MODELS_DIR           (offline setups) -> every sub-folder that looks like a model

Nothing is loaded and nothing is downloaded: this only looks at folder names and file sizes.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List

_EMBEDDING_HINTS = ("embed", "e5", "bge", "gte", "minilm", "mpnet", "sentence", "labse", "nomic", "jina")
_MODEL_FILES = ("config.json", "modules.json", "model.safetensors", "pytorch_model.bin", "model.onnx")


def classify(model_id: str) -> str:
    """'reranker' | 'embedding' | 'other' — a guess from the name, used only to sort suggestions."""
    n = model_id.lower()
    if "rerank" in n:
        return "reranker"
    if any(h in n for h in _EMBEDDING_HINTS):
        return "embedding"
    return "other"


def hf_cache_dir() -> str:
    env = os.getenv("HF_HUB_CACHE")
    if env:
        return env
    home = os.getenv("HF_HOME")
    if home:
        return os.path.join(home, "hub")
    return os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")


def _dir_size(path: str) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))     # blobs are followed through the symlinks
            except OSError:
                continue
    return total


def _has_snapshot(model_dir: str) -> bool:
    snaps = os.path.join(model_dir, "snapshots")
    try:
        for rev in os.listdir(snaps):
            files = os.listdir(os.path.join(snaps, rev))
            if any(f in files for f in _MODEL_FILES):
                return True
    except OSError:
        pass
    return False


def _scan_hf_cache(cache: str) -> List[Dict[str, Any]]:
    out = []
    try:
        names = sorted(os.listdir(cache))
    except OSError:
        return out
    for name in names:
        if not name.startswith("models--"):
            continue
        path = os.path.join(cache, name)
        if not _has_snapshot(path):          # an interrupted download leaves a folder with no usable files
            continue
        model_id = name[len("models--"):].replace("--", "/")
        out.append({"id": model_id, "kind": classify(model_id), "origin": "hf-cache",
                    "path": path, "size_bytes": _dir_size(os.path.join(path, "blobs"))})
    return out


def _scan_models_dir(root: str) -> List[Dict[str, Any]]:
    out = []
    try:
        names = sorted(os.listdir(root))
    except OSError:
        return out
    for name in names:
        path = os.path.join(root, name)
        if os.path.isdir(path) and any(os.path.exists(os.path.join(path, f)) for f in _MODEL_FILES):
            out.append({"id": name, "kind": classify(name), "origin": "models-dir",
                        "path": path, "size_bytes": _dir_size(path)})
    return out


def scan_local_models() -> List[Dict[str, Any]]:
    """Installed models, embedding/reranker candidates first. Never raises."""
    found = _scan_hf_cache(hf_cache_dir())
    root = os.getenv("RAG_MODELS_DIR")
    if root:
        found += _scan_models_dir(root)
    order = {"embedding": 0, "reranker": 1, "other": 2}
    return sorted(found, key=lambda m: (order[m["kind"]], m["id"].lower()))


def estimated_weights_bytes(model_ref: str):
    """Size on disk of a model given as a local path or a Hugging Face id found in the cache; None if unknown."""
    if os.path.isdir(model_ref):
        return _dir_size(model_ref) or None
    for m in scan_local_models():
        if m["id"] == model_ref:
            return m["size_bytes"] or None
    return None
