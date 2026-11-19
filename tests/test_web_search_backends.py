"""
web_search backend order and fallback (ddgs is faked: no network).
Run:  .venv/bin/python -m pytest tests/test_web_search_backends.py -q
"""
import os
import sys
import types

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.agent.tools import web


def install_fake_ddgs(monkeypatch, plan):
    """plan: backend -> list of results | Exception instance. Returns the list of backends that were called."""
    calls = []

    class DDGS:
        def __init__(self, timeout=None):
            pass

        def text(self, query, max_results=10, backend="auto"):
            calls.append(backend)
            outcome = plan.get(backend, [])
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

    monkeypatch.setitem(sys.modules, "ddgs", types.SimpleNamespace(DDGS=DDGS))
    return calls


HIT = [{"title": "t", "href": "https://e.com", "body": "b"}]


def test_default_order_puts_fast_and_productive_backends_first_and_the_slow_one_late():
    order = web.SEARCH_BACKENDS
    assert set(order) == {"auto", "bing", "google", "yahoo", "brave", "duckduckgo"}
    assert order.index("auto") > max(order.index(b) for b in ("google", "bing", "yahoo"))   # measured 1/8, ~4.7s
    assert order[-2:] == ("duckduckgo", "brave")                                             # fail in <0.5s: last resort


def test_stops_at_the_first_backend_that_returns_results(monkeypatch):
    calls = install_fake_ddgs(monkeypatch, {"yahoo": [], "google": HIT, "bing": HIT})
    out = web.search_once("q")
    assert out.status == "ok" and out.results == HIT
    assert calls == ["yahoo", "google"]                      # bing, auto, ... never asked


def test_falls_through_errors_to_a_working_backend(monkeypatch):
    calls = install_fake_ddgs(monkeypatch, {"yahoo": RuntimeError("No results found."),
                                            "google": TimeoutError("timed out"), "bing": HIT})
    out = web.search_once("q")
    assert out.status == "ok" and calls == ["yahoo", "google", "bing"]


def test_all_empty_is_empty_all_rate_limited_is_blocked_all_unreachable_is_network(monkeypatch):
    install_fake_ddgs(monkeypatch, {})
    assert web.search_once("q").status == "empty"
    install_fake_ddgs(monkeypatch, {b: RuntimeError("429 rate limit") for b in web.SEARCH_BACKENDS})
    assert web.search_once("q").status == "blocked"
    install_fake_ddgs(monkeypatch, {b: ConnectionError("connection refused") for b in web.SEARCH_BACKENDS})
    assert web.search_once("q").status == "network"


def test_custom_backend_list_is_respected(monkeypatch):
    calls = install_fake_ddgs(monkeypatch, {"brave": HIT})
    assert web.search_once("q", backends=("brave", "google")).results == HIT
    assert calls == ["brave"]
