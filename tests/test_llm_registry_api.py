"""
เทส provider registry + manager + HTTP API (/api/providers) โดยใช้ SQLite ชั่วคราวและ stub server
- คีย์ไม่หลุดออกทาง API ไม่ว่ากรณีใด
- provider แบบ custom ใช้งานได้ทันทีโดยไม่ต้องแก้โค้ด
รัน:  .venv/bin/python -m pytest tests/test_llm_registry_api.py -q
"""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi import FastAPI
from fastapi.testclient import TestClient

import core.database as database
from core.llm import manager as manager_mod
from core.llm.manager import LLMManager
from core.llm.registry import PRESETS, ProviderRegistry
from core.llm.shared.tool_stream import LLMError
from core.llm.shared.types import Message, ProviderName, ToolSpec
from test_llm_clients import stub  # noqa: F401  (fixture)

SECRET = "sk-super-secret-key-999"


@pytest.fixture
def env(tmp_path, monkeypatch, stub):  # noqa: F811
    monkeypatch.setattr(database, "DB_PATH", str(tmp_path / "t.db"))
    for k in list(os.environ):
        if k.endswith("_API_KEYS") or k.endswith("_MODEL") or k == "DEFAULT_PROVIDER":
            monkeypatch.delenv(k, raising=False)
    db = database.Database()
    mgr = LLMManager(ProviderRegistry(db=db))
    monkeypatch.setattr(manager_mod, "llm_manager", mgr)
    from api.routes import providers
    app = FastAPI()
    app.include_router(providers.router)
    return mgr, TestClient(app), stub


def create_custom(client, stub, **kw):
    body = {"id": "my-vllm", "name": "vLLM ของฉัน", "base_url": stub.url, "api_format": "openai-chat", "api_key": SECRET}
    body.update(kw)
    return client.post("/api/providers", json=body)


def test_presets_seeded_and_listed(env):
    mgr, client, _ = env
    rows = client.get("/api/providers").json()
    ids = [r["id"] for r in rows]
    assert ids == list(PRESETS)  # llamacpp, ollama, gemini, groq, openrouter, openai, anthropic
    by = {r["id"]: r for r in rows}
    assert by["llamacpp"]["builtin"] and by["llamacpp"]["has_key"] is False and by["llamacpp"]["available"] is True
    assert by["anthropic"]["api_format"] == "anthropic-messages" and by["anthropic"]["available"] is False
    for r in rows:
        assert set(r) >= {"id", "name", "base_url", "api_format", "has_key", "models", "enabled", "builtin", "available"}


def test_env_keys_fallback_and_rotation(env, monkeypatch):
    mgr, client, _ = env
    monkeypatch.setenv("GEMINI_API_KEYS", "g1, g2")
    monkeypatch.setenv("MY_VLLM_API_KEYS", "v1")
    gem = mgr.registry.get("gemini")
    assert gem.has_key and gem.public()["key_source"] == "env" and gem.public()["key_count"] == 2
    km = mgr.registry.key_manager(gem)
    assert [km.get_key() for _ in range(3)] == ["g1", "g2", "g1"]
    assert mgr.registry.key_manager(mgr.registry.get("gemini")) is km  # คงตัวเดิม รอบหมุนต่อเนื่อง
    assert gem.available is True
    # custom id ที่มี - ใช้ _ ใน env
    create_custom(client, env[2])
    mgr.registry.save("my-vllm", clear_key=True)
    assert mgr.registry.get("my-vllm").public()["key_source"] == "env"


def test_create_update_delete_custom_and_key_never_leaks(env):
    mgr, client, stub = env
    r = create_custom(client, stub, manual_models=["a-model"])
    assert r.status_code == 200
    assert SECRET not in r.text
    body = r.json()
    assert body["id"] == "my-vllm" and body["has_key"] is True and body["builtin"] is False and body["models"] == ["a-model"]

    assert SECRET not in client.get("/api/providers").text
    # อัปเดตโดยไม่ส่งคีย์ = คีย์เดิมคงอยู่
    r2 = client.post("/api/providers", json={"id": "my-vllm", "name": "ชื่อใหม่"})
    assert r2.json()["has_key"] is True and r2.json()["name"] == "ชื่อใหม่" and r2.json()["base_url"] == stub.url
    assert mgr.registry.get("my-vllm").keys == [SECRET]
    # ลบคีย์
    assert client.post("/api/providers", json={"id": "my-vllm", "clear_key": True}).json()["has_key"] is False
    # ลบ
    assert client.delete("/api/providers/my-vllm").status_code == 200
    assert mgr.registry.get("my-vllm") is None


def test_validation_errors_are_thai_400(env):
    _, client, stub = env
    assert create_custom(client, stub, id="Bad ID").status_code == 400
    assert create_custom(client, stub, base_url="ftp://x").status_code == 400
    assert create_custom(client, stub, api_format="soap").status_code == 400
    r = client.delete("/api/providers/gemini")
    assert r.status_code == 400 and "ลบ" in r.json()["detail"]
    assert client.delete("/api/providers/nope").status_code == 400
    assert client.post("/api/providers/nope/test").status_code == 404


def test_builtin_edit_keeps_preset_flag(env):
    mgr, client, _ = env
    r = client.post("/api/providers", json={"id": "groq", "api_key": SECRET, "enabled": False})
    assert r.json()["builtin"] is True and r.json()["enabled"] is False and SECRET not in r.text
    assert "groq" not in client.get("/api/llm-models").json()


def test_models_refresh_and_manual_merge(env):
    mgr, client, stub = env
    create_custom(client, stub, manual_models=["not-listed"])
    r = client.post("/api/providers/my-vllm/models/refresh")
    assert r.status_code == 200 and r.json()["fetched"] == 2
    p = r.json()["provider"]
    assert p["models"] == ["not-listed", "stub-b", "stub-a"] and p["fetched_models"] == ["stub-b", "stub-a"]
    assert SECRET not in r.text
    stub.mode = "500"
    bad = client.post("/api/providers/my-vllm/models/refresh")
    assert bad.status_code == 502 and SECRET not in bad.text


def test_test_endpoint(env):
    mgr, client, stub = env
    create_custom(client, stub)
    ok = client.post("/api/providers/my-vllm/test").json()
    assert ok["ok"] is True and "2" in ok["message"]
    stub.mode = "401"
    bad = client.post("/api/providers/my-vllm/test").json()
    assert bad["ok"] is False and "API key" in bad["message"] and SECRET not in json.dumps(bad)
    nokey = client.post("/api/providers/openai/test").json()
    assert nokey["ok"] is False


def test_llm_models_contract(env):
    mgr, client, stub = env
    create_custom(client, stub)
    out = client.get("/api/llm-models").json()
    assert "my-vllm" in out and sorted(out["my-vllm"]) == ["stub-a", "stub-b"]
    assert "openai" not in out  # ไม่มีคีย์ -> ไม่พร้อมใช้
    assert "llamacpp" in out  # ไม่ต้องใช้คีย์ (ต่อไม่ได้ก็คืน list ว่าง)


def test_manager_runs_custom_provider_by_id(env):
    mgr, client, stub = env
    create_custom(client, stub)
    msgs = [Message(role="user", content="hi")]
    assert mgr.generate("my-vllm", msgs, model_name="whatever").text == "สวัสดีจาก chat"
    assert stub.requests[-1]["body"]["model"] == "whatever"  # id ที่ไม่อยู่ในรายการถูกส่งไปตามนั้น
    assert stub.requests[-1]["headers"]["Authorization"] == f"Bearer {SECRET}"
    chunks = list(mgr.chat_stream(ProviderName("my-vllm"), msgs, [ToolSpec("t", "d")], "m"))
    assert chunks[-1].kind == "finish"
    # ไม่ระบุโมเดล + ไม่มีรายการ -> ถาม /models แล้วใช้ตัวแรก
    mgr.generate("my-vllm", msgs)
    assert stub.requests[-1]["body"]["model"] in ("stub-b", "stub-a")


def test_manager_unknown_or_disabled_provider(env):
    mgr, client, stub = env
    with pytest.raises(LLMError) as e:
        mgr.generate("ghost", [Message(role="user", content="x")])
    assert e.value.retryable is False
    create_custom(client, stub, enabled=False)
    with pytest.raises(LLMError):
        list(mgr.chat_stream("my-vllm", [Message(role="user", content="x")], [], "m"))


def test_each_api_format_is_routed_to_its_client(env):
    mgr, client, stub = env
    from core.llm.anthropic_messages.client import AnthropicMessagesClient
    from core.llm.openai_chat.client import OpenAIChatClient
    from core.llm.openai_responses.client import OpenAIResponsesClient
    for fmt, cls in [("openai-chat", OpenAIChatClient), ("openai-responses", OpenAIResponsesClient), ("anthropic-messages", AnthropicMessagesClient)]:
        create_custom(client, stub, id=f"p-{fmt}", api_format=fmt)
        assert type(mgr._client(f"p-{fmt}", "m")) is cls


def test_builtin_clients(env):
    mgr, client, stub = env
    from core.llm.llamacpp.client import LlamaCppClient
    from core.llm.ollama.client import OllamaClient
    client.post("/api/providers", json={"id": "llamacpp", "base_url": "http://127.0.0.1:9999"})
    c = mgr._client("llamacpp")
    assert isinstance(c, LlamaCppClient) and c.cfg.port == 9999 and c.model_name  # ชื่อโมเดล floor ของ llama-server
    assert isinstance(mgr._client("ollama", "x"), OllamaClient)
    # ที่อยู่ของ preset ที่ตรงกับค่าเริ่มต้นไม่ถูกบันทึกทับ (ยังตาม env)
    assert mgr.registry.db.get_provider_row("gemini")["base_url"] == ""


def test_defaults_from_settings_then_env(env, monkeypatch):
    mgr, client, stub = env
    assert mgr.default_provider() == "llamacpp"
    monkeypatch.setenv("DEFAULT_PROVIDER", "groq")
    assert mgr.default_provider() == "groq"
    mgr.registry.db.set_setting("gen_provider", "my-vllm")
    mgr.registry.db.set_setting("gen_model", "chosen-model")
    assert mgr.default_provider() == "my-vllm" and mgr.default_model() == "chosen-model"
    assert client.get("/api/llm-default").json() == {"provider": "my-vllm", "model": "chosen-model"}
    monkeypatch.setenv("GROQ_MODEL", "from-env")
    assert mgr.default_model("groq") == "from-env"


def test_legacy_provider_name_accepts_custom_ids():
    assert ProviderName("groq") is ProviderName.GROQ
    assert ProviderName("my-x") == "my-x" and ProviderName("MY-X").value == "my-x"
