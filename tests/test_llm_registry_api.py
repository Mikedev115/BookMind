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

import bookmind.platform.db as database
from bookmind.providers import manager as manager_mod
from bookmind.providers.manager import LLMManager
from bookmind.providers.registry import PRESETS, ProviderRegistry
from bookmind.providers.shared.tool_stream import LLMError
from bookmind.providers.shared.types import Message, ToolSpec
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
    from bookmind.api.routes import providers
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
    assert ids == list(PRESETS)  # llamacpp, ollama, lmstudio — ของ local ที่มากับระบบ
    by = {r["id"]: r for r in rows}
    assert by["llamacpp"]["builtin"] and by["llamacpp"]["has_key"] is False and by["llamacpp"]["available"] is True
    assert by["lmstudio"]["requires_key"] is False and by["lmstudio"]["available"] is True
    for r in rows:
        assert set(r) >= {"id", "name", "base_url", "api_format", "has_key", "models", "enabled", "builtin", "available"}


def test_env_keys_fallback_and_rotation(env, monkeypatch):
    mgr, client, stub = env
    # custom id ที่มี - ใช้ _ ใน env
    monkeypatch.setenv("MY_VLLM_API_KEYS", "g1, g2")
    create_custom(client, stub)
    mgr.registry.save("my-vllm", clear_key=True)
    p = mgr.registry.get("my-vllm")
    assert p.has_key and p.public()["key_source"] == "env" and p.public()["key_count"] == 2
    km = mgr.registry.key_manager(p)
    assert [km.get_key() for _ in range(3)] == ["g1", "g2", "g1"]
    assert mgr.registry.key_manager(mgr.registry.get("my-vllm")) is km  # คงตัวเดิม รอบหมุนต่อเนื่อง
    assert p.available is True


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
    r = client.delete("/api/providers/llamacpp")
    assert r.status_code == 400 and "ลบ" in r.json()["detail"]
    assert client.delete("/api/providers/nope").status_code == 400
    assert client.post("/api/providers/nope/test").status_code == 404


def test_builtin_edit_keeps_preset_flag(env):
    mgr, client, _ = env
    r = client.post("/api/providers", json={"id": "ollama", "api_key": SECRET, "enabled": False})
    assert r.json()["builtin"] is True and r.json()["enabled"] is False and SECRET not in r.text
    assert "ollama" not in client.get("/api/llm-models").json()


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
    # ค่ายภายนอกไม่ได้มากับระบบแล้ว — ยิงไปที่ id ที่ไม่มี = 404
    assert client.post("/api/providers/openai/test").status_code == 404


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
    chunks = list(mgr.chat_stream("my-vllm", msgs, [ToolSpec("t", "d")], "m"))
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
    from bookmind.providers.anthropic_messages.client import AnthropicMessagesClient
    from bookmind.providers.openai_chat.client import OpenAIChatClient
    from bookmind.providers.openai_responses.client import OpenAIResponsesClient
    for fmt, cls in [("openai-chat", OpenAIChatClient), ("openai-responses", OpenAIResponsesClient), ("anthropic-messages", AnthropicMessagesClient)]:
        create_custom(client, stub, id=f"p-{fmt}", api_format=fmt)
        assert type(mgr._client(f"p-{fmt}", "m")) is cls


def test_builtin_clients(env):
    mgr, client, stub = env
    from bookmind.providers.llamacpp.client import LlamaCppClient
    from bookmind.providers.ollama.client import OllamaClient
    client.post("/api/providers", json={"id": "llamacpp", "base_url": "http://127.0.0.1:9999"})
    c = mgr._client("llamacpp")
    assert isinstance(c, LlamaCppClient) and c.cfg.port == 9999 and c.model_name  # ชื่อโมเดล floor ของ llama-server
    assert isinstance(mgr._client("ollama", "x"), OllamaClient)
    # ที่อยู่ของ preset ที่ตรงกับค่าเริ่มต้นไม่ถูกบันทึกทับ (ยังตาม env)
    assert mgr.registry.db.get_provider_row("ollama")["base_url"] == ""


def test_defaults_from_settings_then_env(env, monkeypatch):
    mgr, client, stub = env
    assert mgr.default_provider() == "llamacpp"
    monkeypatch.setenv("DEFAULT_PROVIDER", "ollama")
    assert mgr.default_provider() == "ollama"
    mgr.registry.db.set_setting("gen_provider", "my-vllm")
    mgr.registry.db.set_setting("gen_model", "chosen-model")
    assert mgr.default_provider() == "my-vllm" and mgr.default_model() == "chosen-model"
    assert client.get("/api/llm-default").json() == {"provider": "my-vllm", "model": "chosen-model"}
    monkeypatch.setenv("OLLAMA_MODEL", "from-env")
    assert mgr.default_model("ollama") == "from-env"


def test_defaults_are_the_three_local_servers(env):
    """ค่าเริ่มต้น = 3 เจ้า local ที่ไม่ต้องใช้คีย์ เปิดแอปแล้วเลือกใช้ได้เลย"""
    _, client, _ = env
    assert list(PRESETS) == ["llamacpp", "ollama", "lmstudio"]
    rows = {r["id"]: r for r in client.get("/api/providers").json()}
    for pid, url in [("llamacpp", "http://127.0.0.1:8080"),
                    ("ollama", "http://localhost:11434"),
                    ("lmstudio", "http://localhost:1234/v1")]:
        r = rows[pid]
        assert r["builtin"] is True and r["requires_key"] is False and r["available"] is True
        assert r["base_url"] == url, (pid, r["base_url"])


def test_legacy_vendor_rows_are_dropped_on_seed(env):
    """ค่ายภายนอกที่เคยมากับระบบต้องไม่ค้างเป็นแถวเปล่า (base_url ว่าง = กดใช้ไม่ได้)"""
    mgr, _, _ = env
    mgr.registry.db.insert_provider_row(
        "gemini", ignore_existing=True, name="Google Gemini", base_url="",
        api_format="openai-chat", api_keys="", models="[]", manual_models="[]",
        models_fetched_at=0, enabled=1, builtin=1,
    )
    fresh = ProviderRegistry(db=mgr.registry.db)
    ids = [p.id for p in fresh.list()]
    assert "gemini" not in ids
    assert ids == ["llamacpp", "ollama", "lmstudio"]
