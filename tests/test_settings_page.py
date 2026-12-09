"""
What the Settings page adds to the server: tools that can be switched off, the tokenizer preview,
and the version/about payload. The page itself is static; these are the three pieces it calls
that did not exist before.

Run:  .venv/bin/python -m pytest tests/test_settings_page.py -q
"""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from bookmind.api.routes import rag_models
from bookmind.api.routes import tools as tools_routes
from bookmind.platform import db as db_module
from bookmind.tools import registry


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(rag_models.router)
    app.include_router(tools_routes.router)
    return TestClient(app)


def _no_tools_disabled(monkeypatch, value=""):
    """Keep the real settings table out of the test: the registry reads tools_disabled on every call."""
    monkeypatch.setattr(
        db_module.db, "get_setting",
        lambda key, default=None: value if key == "tools_disabled" else default,
    )


def test_build_tools_drops_a_disabled_tool(monkeypatch):
    _no_tools_disabled(monkeypatch, json.dumps(["web_fetch"]))
    names = [t.name for t in registry.build_tools(use_web_search=True, has_attachment=True)]
    assert "web_fetch" not in names
    assert "web_search" in names          # only the named tool goes, not its whole group
    assert "search_books" in names and "read_attachment" in names


def test_build_tools_keeps_everything_by_default(monkeypatch):
    _no_tools_disabled(monkeypatch, "")
    names = [t.name for t in registry.build_tools(use_web_search=True)]
    assert set(names) == {n for n in registry.CATALOG if n != "read_attachment"}


def test_tools_endpoint_reports_the_catalog_and_the_switch(monkeypatch, client):
    _no_tools_disabled(monkeypatch, json.dumps(["read_output"]))
    body = client.get("/api/tools").json()
    assert {t["name"] for t in body["tools"]} == set(registry.CATALOG)
    assert [t["name"] for t in body["tools"] if t["disabled"]] == ["read_output"]
    assert all(t["label"] and t["description"] for t in body["tools"])
    assert len(body["groups"]) == 3


def test_tokenize_preview_uses_the_requested_tokenizer(client):
    body = client.get("/api/tokenize", params={"text": "ค้นหาหนังสือ", "tokenizer": "simple"}).json()
    assert body["tokenizer"] == "simple"
    assert body["tokens"] == ["ค้นหาหนังสือ"]


def test_about_reports_the_package_version():
    from bookmind import __version__
    from bookmind.api.app import app as real_app

    body = TestClient(real_app).get("/api/about").json()
    assert body["version"] == __version__
    assert body["python"] and body["base_dir"]
