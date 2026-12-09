"""P8: documents table migration, the re-parse API contract, and the two measurement scripts.

The API test drives the real FastAPI app with a fake ingestor, so it checks routing, validation
and the background hand-off without loading a model or writing an index.
"""
import json
import os
import sqlite3
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


# ── documents table: parse provenance ───────────
OLD_SCHEMA = """
CREATE TABLE documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    filename TEXT,
    book_title TEXT,
    category TEXT,
    status TEXT DEFAULT 'pending',
    total_chunks INTEGER DEFAULT 0,
    error_message TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
)
"""


def _columns(conn):
    return {row[1] for row in conn.execute("PRAGMA table_info(documents)")}


def test_migration_adds_parse_columns_to_an_old_table(tmp_path, monkeypatch):
    import bookmind.platform.db as database_module

    db_path = tmp_path / "old.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute(OLD_SCHEMA)

    monkeypatch.setattr(database_module, "DB_PATH", str(db_path))
    database_module.Database()                      # __init__ runs the migration
    with sqlite3.connect(db_path) as conn:
        assert {"parser", "parser_version", "ocr", "parsed_at"} <= _columns(conn)

    database_module.Database()                      # running it again must not fail (ALTER is guarded)
    with sqlite3.connect(db_path) as conn:
        assert {"parser", "parser_version", "ocr", "parsed_at"} <= _columns(conn)


def test_update_parse_info_writes_the_row(tmp_path, monkeypatch):
    import bookmind.platform.db as database_module

    monkeypatch.setattr(database_module, "DB_PATH", str(tmp_path / "bookmind.db"))
    db = database_module.Database()
    doc_id = db.add_document(filename="a.pdf", book_title="A")
    db.update_parse_info(doc_id, parser="docling", ocr="typhoon", parser_version="2.1")
    row = db.get_document(doc_id)
    assert row["parser"] == "docling" and row["ocr"] == "typhoon"
    assert row["parsed_at"]


# ── re-parse API ────────────────────────────────
class FakeIngestor:
    def __init__(self):
        self.removed = []
        self.queued = []
        self.creator = self

    def remove_document(self, doc_id, titles=()):
        self.removed.append(doc_id)
        return 0

    async def process_document(self, doc_id, filepath, book_title, category, parser=None, ocr=None):
        self.queued.append({"doc_id": doc_id, "parser": parser, "ocr": ocr})


@pytest.fixture()
def api(tmp_path, monkeypatch):
    import bookmind.platform.db as database_module
    from bookmind.platform import library
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    import bookmind.api.routes.admin as admin_module

    monkeypatch.setattr(database_module, "DB_PATH", str(tmp_path / "bookmind.db"))
    db = database_module.Database()
    monkeypatch.setattr(admin_module, "db", db)

    uploads = tmp_path / "uploads"
    uploads.mkdir()
    (uploads / "a.pdf").write_bytes(b"%PDF-1.4 none")
    monkeypatch.setattr(library, "upload_dir", lambda: str(uploads))
    monkeypatch.setattr(admin_module, "library", library)

    ingestor = FakeIngestor()
    monkeypatch.setattr(admin_module, "get_ingestor", lambda: ingestor)

    app = FastAPI()
    app.include_router(admin_module.router)
    return TestClient(app), db, ingestor, uploads


def test_unknown_document_is_a_404(api):
    client, _db, _ingestor, _uploads = api
    response = client.post("/api/documents/999/reparse", json={})
    assert response.status_code == 404


def test_unknown_parser_is_refused_with_the_known_names(api):
    client, db, ingestor, _uploads = api
    doc_id = db.add_document(filename="a.pdf", book_title="A")
    response = client.post(f"/api/documents/{doc_id}/reparse", json={"parser": "not-a-parser"})
    assert response.status_code == 400
    assert "pymupdf" in response.json()["message"]
    assert ingestor.removed == []


def test_reparse_drops_old_chunks_and_queues_the_chosen_parser(api):
    client, db, ingestor, _uploads = api
    doc_id = db.add_document(filename="a.pdf", book_title="A")
    response = client.post(f"/api/documents/{doc_id}/reparse", json={"parser": "pymupdf"})
    assert response.status_code == 200 and response.json()["success"]
    assert ingestor.removed == [doc_id]
    assert ingestor.queued and ingestor.queued[0]["parser"] == "pymupdf"
    assert ingestor.queued[0]["doc_id"] == doc_id


def test_reparse_of_a_missing_file_says_so(api):
    client, db, ingestor, uploads = api
    doc_id = db.add_document(filename="gone.pdf", book_title="Gone")
    response = client.post(f"/api/documents/{doc_id}/reparse", json={})
    assert response.status_code == 404
    assert ingestor.queued == []


# ── parser bake-off script ─────────────────────
def test_bake_off_explains_an_empty_folder(tmp_path, capsys):
    import scripts.eval_parsers as bake
    assert bake.main(["--dir", str(tmp_path)]) == 0
    assert "ไม่พบไฟล์ PDF" in capsys.readouterr().out


def test_bake_off_compares_parsers_on_one_pdf(tmp_path, capsys):
    import pymupdf
    import scripts.eval_parsers as bake

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_textbox(pymupdf.Rect(72, 72, 523, 700),
                        "BookMind parses Thai ภาษาไทย and keeps headings", fontsize=12)
    doc.save(str(tmp_path / "one.pdf"))
    doc.close()

    assert bake.main(["--dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "pymupdf" in out and "one.pdf" in out
    assert "| file | parser |" in out


def test_thai_share_counts_thai_letters_only():
    import scripts.eval_parsers as bake
    assert bake.thai_share("ภาษาไทย") == 1.0
    assert bake.thai_share("abc") == 0.0
    assert 0.0 < bake.thai_share("ไทย abc") < 1.0


# ── sweep script ────────────────────────────────
def test_sweep_and_eval_cli_help():
    import subprocess
    for script in ("scripts/eval_sweep.py", "scripts/eval_parsers.py"):
        result = subprocess.run([sys.executable, script, "--help"], cwd=ROOT,
                                capture_output=True, text=True, timeout=60)
        assert result.returncode == 0, result.stderr
