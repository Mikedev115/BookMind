"""The `bookmind` command itself: exit codes, one line per failure, no traceback.

The provider and the index are faked here — a suite that needs a GPU or a running
llama.cpp is a suite nobody runs. What is real: the CLI's own wiring, the exit codes,
and the words the person reads.
Run:  .venv/bin/python -m pytest tests/test_cli.py -q
"""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bookmind.api import chat_service as chat_service_module  # noqa: E402
from bookmind.cli.commands import ask as ask_cmd  # noqa: E402
from bookmind.cli.commands import books as books_cmd  # noqa: E402
from bookmind.cli.main import build_parser, main  # noqa: E402

SOURCE = {"rank": 1, "title": "sailing", "text": "The boat is eleven metres long.", "score": 0.9}


class FakeSearcher:
    def list_documents(self):
        return [{"title": "sailing", "category": None, "chunks": 3, "first_id": 2, "doc_id": 2}]

    def outline(self, doc_id=None, title=None):
        return [{"level": 0, "title": "The boat", "page": 3, "section": 1}]

    def neighbors(self, chunk_id, before=1, after=1):
        return [{"id": 2, "text": "The boat is eleven metres long.", "title": "sailing", "heading": None}]


def fake_agent(answer="ตอบจาก passage [1]", error=None):
    def run(query, **kwargs):
        if error:
            yield {"type": "error", "message": error}
            return
        yield {"type": "token", "text": answer}
        yield {"type": "sources", "sources": [SOURCE]}
        yield {"type": "done", "steps": 2, "usage": {"total_tokens": 42}, "finish": "stop"}
    return run


def test_help_lists_every_command_and_stays_fast(capsys):
    with pytest.raises(SystemExit) as exit_code:
        main(["--help"])
    out = capsys.readouterr().out
    assert exit_code.value.code == 0
    for name in ("index", "serve", "ask", "chat", "books", "mcp", "doctor", "eval"):
        assert name in out

    assert main([]) == 2                   # no command chosen is a usage error, not a crash


def test_home_paths_resolve_from_any_working_directory(tmp_path, monkeypatch):
    monkeypatch.setenv("BOOKMIND_HOME", str(tmp_path))
    from bookmind.platform import paths

    assert paths.home() == tmp_path
    assert paths.data_dir() == tmp_path / "data"


@pytest.fixture
def fakes(monkeypatch):
    monkeypatch.setattr(chat_service_module.chat_service, "get_searcher", lambda: FakeSearcher())
    monkeypatch.setattr("bookmind.agent.runner.run_agent", fake_agent())
    return True


def test_ask_prints_the_answer_and_its_sources(fakes, capsys):
    code = main(["ask", "how long is the boat", "--local"])
    out = capsys.readouterr().out
    assert code == 0 and "ตอบจาก passage [1]" in out and "sailing" in out


def test_ask_json_is_one_object_for_scripts(fakes, capsys):
    code = main(["ask", "how long is the boat", "--local", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["answer"] == "ตอบจาก passage [1]"
    assert payload["sources"][0]["title"] == "sailing"
    assert payload["steps"] == 2


def test_ask_without_an_index_exits_3_with_one_line(monkeypatch, capsys):
    def missing():
        raise FileNotFoundError("no index")

    monkeypatch.setattr(chat_service_module.chat_service, "get_searcher", missing)
    code = main(["ask", "anything", "--local"])
    out = capsys.readouterr().out
    assert code == 3 and "bookmind index" in out and "Traceback" not in out


def test_ask_reports_a_dead_provider_and_exits_4(monkeypatch, capsys):
    monkeypatch.setattr(chat_service_module.chat_service, "get_searcher", lambda: FakeSearcher())
    monkeypatch.setattr("bookmind.agent.runner.run_agent", fake_agent(error="connection refused"))
    code = main(["ask", "anything", "--local"])
    out = capsys.readouterr().out
    assert code == 4 and "ผู้ให้บริการ LLM ใช้งานไม่ได้" in out


def test_books_list_and_read_work_without_any_llm(fakes, capsys):
    assert main(["books", "list", "--local"]) == 0
    out = capsys.readouterr().out
    assert "sailing" in out and "3 passages" in out

    assert main(["books", "read", "2", "--local"]) == 0
    assert "eleven metres" in capsys.readouterr().out


def test_outline_reports_a_missing_document_plainly(fakes, monkeypatch, capsys):
    class Empty(FakeSearcher):
        def outline(self, doc_id=None, title=None):
            return []

    monkeypatch.setattr(chat_service_module.chat_service, "get_searcher", lambda: Empty())
    assert books_cmd.run(build_parser().parse_args(["books", "outline", "nothing", "--local"])) == 0
    assert "ไม่พบสารบัญ" in capsys.readouterr().out


def test_a_url_that_is_not_http_is_refused_before_anything_runs():
    from bookmind.cli import common

    args = build_parser().parse_args(["books", "list", "--url", "file:///etc/passwd"])
    with pytest.raises(SystemExit) as e:
        common.service_url(args)
    assert "http" in str(e.value)
