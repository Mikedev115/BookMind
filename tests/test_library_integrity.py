"""
Library integrity: the document lifecycle keeps the index, the source files and the documents table in step.

  1. deleting a document removes its chunks from the index (it can no longer be searched or cited)
  2. the first upload on a fresh install (no index yet) works; a failed upload leaves nothing behind
  3. books built with build_index are registered, so the library can list / retry / delete them
  4. chunks start and end at word boundaries (Thai included), never mid-word or mid-character
  5. chat attachments live outside the library folder, are purged, and only they can be attached

Everything runs on a temp dir with fake embedder/reranker adapters (no model download).
Run:  .venv/bin/python -m pytest tests/test_library_integrity.py -q
"""
import asyncio
import os
import sys
import time
import unicodedata

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from bookmind import config
import bookmind.platform.db as database
from bookmind.platform import library
from bookmind.rag import registry
from bookmind.rag.index_meta import ChunkDocs, IndexPaths, read_docs, read_meta
from bookmind.rag.creator import RAGCreator, TextChunker, _hard_slices

registry._ensure_builtins()   # the most recently registered adapter wins: built-ins first, so the fakes below override them
from test_retrieval_index import DOC_A, DOC_B  # noqa: E402,F401  (registers the fake embedder/reranker)

THAI = ("กัปตันวิเชียรเริ่มต้นการเดินทางรอบอ่าวไทยด้วยเรือใบขนาดสิบเอ็ดเมตร ชื่อเรือว่าลมสงบ "
        "เรือลำนี้ต่อโดยอู่ช่างบุญช่วยที่จังหวัดสมุทรสงคราม ใช้ไม้ตะเคียนทองเป็นโครงหลัก ")


# ═══════════ 4. chunker ═══════════
def _no_cut_words(chunks, source):
    """Every whitespace-separated word of every chunk is a complete word of the source."""
    vocab = set(source.split())
    return all(w in vocab for c in chunks for w in c.split())


def test_chunker_english_never_cuts_a_word():
    text = " ".join(f"Sailing{n} is a skill that takes patience, practice and respect for the weather." for n in range(40))
    chunks = TextChunker(300, 60).chunk(text)
    assert len(chunks) > 3
    assert all(len(c) <= 300 for c in chunks)
    assert _no_cut_words(chunks, text)
    assert chunks[0].startswith("Sailing0") and chunks[-1].endswith("weather.")


def test_chunker_thai_with_spaces_cuts_between_words():
    text = THAI * 12                                    # one 1,500+ char paragraph
    chunks = TextChunker(500, 100).chunk(text)
    assert len(chunks) >= 3 and all(len(c) <= 500 for c in chunks)
    assert _no_cut_words(chunks, text)
    for c in chunks:
        assert unicodedata.category(c[0])[0] != "M"     # no orphan vowel/tone mark at the start


def test_chunker_thai_without_spaces_uses_word_boundaries():
    text = "".join(THAI.replace(" ", "") + str(n) for n in range(10))     # not periodic: positions are unambiguous
    chunks = TextChunker(400, 80).chunk(text)
    assert len(chunks) >= 3 and all(len(c) <= 400 for c in chunks)
    for c in chunks:
        assert c in text                                # exact substrings: nothing normalised away
        assert unicodedata.category(c[0])[0] != "M" and c[-1] not in "เแโใไ"
    # consecutive chunks overlap or touch: nothing between them is lost
    pos, covered = 0, 0
    for c in chunks:
        start = text.find(c, max(0, pos - 1))
        assert 0 <= start <= covered
        pos, covered = start, max(covered, start + len(c))
    assert covered == len(text)


def test_hard_slices_keep_character_clusters_together():
    for text in ("กั" * 500, "เก" * 500, "x" * 1000):
        out = _hard_slices(text, 99)
        assert "".join(out) == text and all(0 < len(s) <= 99 for s in out)
        assert all(unicodedata.category(s[0])[0] != "M" for s in out)
        assert all(s[-1] not in "เแโใไ" for s in out)


def test_chunker_overlap_is_whole_trailing_words():
    text = " ".join(f"word{n:03d}" for n in range(120))
    chunks = TextChunker(200, 50).chunk(text)
    for prev, nxt in zip(chunks, chunks[1:]):
        shared = [w for w in nxt.split()[:8] if w in prev.split()]
        assert shared, "next chunk should repeat the end of the previous one"
        tail = prev.split()[-len(shared):]
        assert nxt.split()[:len(shared)] == tail and len(" ".join(tail)) <= 50


def test_chunker_heading_starts_a_new_chunk_and_prefix_is_kept():
    text = "# Part one\n" + ("alpha beta gamma. " * 12) + "\n## Part two\n" + ("delta epsilon zeta. " * 12)
    chunks = TextChunker(500, 100).chunk(text, metadata_prefix="[Book]")
    assert len(chunks) == 2
    assert all(c.startswith("[Book]\n") for c in chunks)
    assert chunks[1].split("\n")[1] == "## Part two"
    assert "delta" not in chunks[0]


def test_chunker_edge_cases():
    c = TextChunker(500, 100)
    assert c.chunk("") == [] and c.chunk("  \n \n") == []
    assert c.chunk("short text") == ["short text"]
    tiny = TextChunker(10, 4).chunk("supercalifragilistic expialidocious " * 3)   # words longer than the limit
    assert tiny and all(len(x) <= 10 for x in tiny)


# ═══════════ index removal ═══════════
@pytest.fixture
def lib(tmp_path, monkeypatch):
    settings = {"embedding_model": "fake-embed-a", "reranker_model": "fake-rerank",
                "keyword_tokenizer": "char-ngram", "relevance_threshold": "0.0"}
    monkeypatch.setattr(config, "_db_raw", lambda k: settings.get(k))
    for v in ("EMBEDDING_MODEL", "RERANKER_MODEL"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setattr(config, "DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(config, "STORAGE_DIR", str(tmp_path / "storage"))
    monkeypatch.setattr(config, "RERANK_SCORE_GAP", 10.0, raising=False)
    monkeypatch.setattr(database, "DB_PATH", str(tmp_path / "t.db"))
    database.db.init_db()

    from bookmind.api.routes import admin, chat
    from bookmind.api.chat_service import chat_service
    monkeypatch.setattr(chat_service, "_searcher", None)
    monkeypatch.setattr(admin, "_ingestor", None)
    app = FastAPI()
    app.include_router(admin.router)
    app.include_router(chat.router)
    os.makedirs(library.upload_dir(), exist_ok=True)
    return type("Lib", (), {"client": TestClient(app), "service": chat_service, "admin": admin, "chat": chat,
                            "paths": IndexPaths(config.STORAGE_DIR, config.INDEX_NAME), "root": tmp_path})


def test_chunkdocs_remove_renumbers_and_falls_back_to_title():
    d = ChunkDocs()
    d.append(2, 1, "A", None)
    d.append(3, None, "B", None)
    d.append(1, 3, "C", None)
    assert d.remove(doc_id=99) == []
    assert d.remove(doc_id=3, titles=["B"]) == [5]                  # an id match never falls through to the title
    assert d.remove(doc_id=7, titles=["B", ""]) == [2, 3, 4]        # no such id -> id-less entry titled "B"
    assert [x["title"] for x in d.documents] == ["A"] and d.chunk_doc == [0, 0]


def test_remove_document_drops_chunks_everywhere(lib):
    c = RAGCreator()
    c.update_index(DOC_A, doc_id=11, title="Fruit Book", category="Food")
    c.update_index(DOC_B, doc_id=12, title="Rust Book", category="Tech")
    before = read_meta(lib.paths)

    assert c.remove_document(11) == 3
    meta = read_meta(lib.paths)
    assert meta["chunks"] == 2 and meta["embedding"] == before["embedding"]      # vectors not re-labelled
    assert meta["created_at"] == before["created_at"]
    assert [d["doc_id"] for d in read_docs(lib.paths).documents] == [12]

    from bookmind.rag.service import RAGSearcher
    s = RAGSearcher()
    s.load_index()
    assert s.data == DOC_B and s.pipeline._state.dense.count() == 2
    assert all(h["title"] == "Rust Book" for h in s.search_detailed("apples orchards pollination", top_k=5))
    assert s.search("Cargo crates", top_k=1)[0][0] == DOC_B[1]
    assert s.get_chunk(0)["text"] == DOC_B[0] and s.get_chunk(2) is None
    assert s.pipeline._state.keyword.search("apples", 5) == {}                   # keyword side forgot it too

    assert c.remove_document(11) == 0 and c.remove_document(404) == 0           # nothing left to remove


def test_remove_document_falls_back_to_title_for_legacy_indexes(lib):
    c = RAGCreator()
    c.update_index(DOC_A, doc_id=None, title="Fruit Book")
    c.update_index(DOC_B, doc_id=None, title="Rust Book")
    assert c.remove_document(5, titles=["Fruit Book"]) == 3
    assert read_meta(lib.paths)["chunks"] == 2


def test_removing_the_last_document_removes_the_index(lib):
    c = RAGCreator()
    c.update_index(DOC_B, doc_id=12, title="Rust Book")
    assert c.remove_document(12) == 2
    assert not any(os.path.exists(p) for p in (lib.paths.store, lib.paths.keyword,
                                               lib.paths.docs, lib.paths.meta))


# ═══════════ 1 + 2. upload / delete through the API ═══════════
def upload(lib, name, text, **form):
    return lib.client.post("/api/upload", files={"file": (name, text.encode(), "text/markdown")}, data=form)


FRUIT = "# Fruit\n\n" + "\n".join(DOC_A) + "\n"
RUST = "# Rust\n\n" + "\n".join(DOC_B) + "\n"


def search(lib, q):
    return lib.service.get_searcher().search_detailed(q, top_k=5)


def test_first_upload_on_a_fresh_install_builds_the_index(lib):
    assert not os.path.exists(lib.paths.store)
    r = upload(lib, "fruit.md", FRUIT, book_title="Fruit Book", category="Food")
    assert r.status_code == 200 and r.json()["success"], r.text
    doc = lib.client.get("/api/documents").json()["documents"][0]
    assert doc["status"] == "COMPLETED" and doc["total_chunks"] >= 1 and doc["error_message"] is None
    assert os.path.exists(lib.paths.store)
    hits = search(lib, "pollination of apples")                    # the running service sees the new index
    assert hits and hits[0]["doc_id"] == doc["id"]
    upload(lib, "rust.md", RUST, book_title="Rust Book")           # second upload hot-reloads the searcher
    assert {h["title"] for h in search(lib, "Cargo builds Rust")} >= {"Rust Book"}


def test_failed_upload_leaves_no_row_and_no_file(lib, monkeypatch):
    def boom():
        raise RuntimeError("disk on fire")
    monkeypatch.setattr(lib.admin, "get_ingestor", boom)
    r = upload(lib, "fruit.md", FRUIT)
    assert r.status_code == 500 and r.json()["success"] is False
    assert lib.client.get("/api/documents").json() == {"documents": []}
    assert os.listdir(library.upload_dir()) == []


def test_upload_filename_cannot_escape_the_library_folder(lib):
    r = upload(lib, "../../evil.md", FRUIT)
    assert r.status_code == 200
    assert os.listdir(library.upload_dir()) == ["evil.md"]
    assert not (lib.root / "evil.md").exists() and not (lib.root.parent / "evil.md").exists()
    assert lib.client.get("/api/documents").json()["documents"][0]["filename"] == "evil.md"


def test_delete_removes_chunks_file_and_row(lib):
    a = upload(lib, "fruit.md", FRUIT, book_title="Fruit Book").json()["doc_id"]
    b = upload(lib, "rust.md", RUST, book_title="Rust Book").json()["doc_id"]
    assert {h["doc_id"] for h in search(lib, "apples orchards")} >= {a}

    r = lib.client.delete(f"/api/documents/{a}")
    assert r.status_code == 200 and r.json()["success"] and r.json()["chunks_removed"] >= 1 and r.json()["file_removed"]
    assert [d["id"] for d in lib.client.get("/api/documents").json()["documents"]] == [b]
    assert os.listdir(library.upload_dir()) == ["rust.md"]
    assert all(h["doc_id"] == b for h in search(lib, "apples orchards pollination"))   # no longer retrievable
    assert [d["title"] for d in lib.service.get_searcher().list_documents()] == ["Rust Book"]

    # a rebuild does not bring it back (its source file is gone too)
    RAGCreator().build_and_save(register=True)
    assert all(h["doc_id"] == b for h in search(lib, "apples orchards pollination"))

    assert lib.client.delete(f"/api/documents/{a}").status_code == 404


def test_deleting_the_last_document_empties_the_library(lib):
    a = upload(lib, "rust.md", RUST, book_title="Rust Book").json()["doc_id"]
    assert lib.client.delete(f"/api/documents/{a}").json()["success"]
    assert not os.path.exists(lib.paths.store)
    with pytest.raises(FileNotFoundError):                      # the book tools turn this into "library is empty"
        lib.service.get_searcher()
    assert upload(lib, "rust.md", RUST).json()["success"]       # and the library can be filled again
    assert search(lib, "Cargo crates")


def test_a_file_shared_by_two_rows_is_kept_until_the_last_is_deleted(lib):
    a = upload(lib, "x.md", FRUIT, book_title="One").json()["doc_id"]
    b = upload(lib, "x.md", FRUIT, book_title="Two").json()["doc_id"]
    assert lib.client.delete(f"/api/documents/{a}").json()["file_removed"] is False
    assert os.listdir(library.upload_dir()) == ["x.md"]
    assert lib.client.delete(f"/api/documents/{b}").json()["file_removed"] is True


def test_retry_replaces_instead_of_duplicating(lib):
    a = upload(lib, "fruit.md", FRUIT, book_title="Fruit Book").json()["doc_id"]
    n = read_meta(lib.paths)["chunks"]
    assert lib.client.post(f"/api/retry/{a}").json()["success"]
    assert read_meta(lib.paths)["chunks"] == n
    assert lib.client.post("/api/retry/999").json()["success"] is False


def test_document_deleted_while_processing_leaves_no_chunks(lib):
    path = os.path.join(library.upload_dir(), "ghost.md")
    with open(path, "w") as f:
        f.write(RUST)
    ing = lib.admin.get_ingestor()
    asyncio.run(ing.process_document(777, path, "Ghost", None))      # row 777 does not exist (deleted meanwhile)
    assert not os.path.exists(lib.paths.store)


# ═══════════ 3. build_index registers its books ═══════════
def test_build_registers_documents_and_they_can_be_managed(lib):
    src = lib.root / "books"
    src.mkdir()
    (src / "fruit.md").write_text(FRUIT)
    (src / "rust.md").write_text(RUST)
    (src / "11111111-2222-4333-8444-555555555555.md").write_text("an old chat attachment")   # legacy temp name
    assert RAGCreator().build_and_save(source_path=str(src), register=True)

    docs = {d["filename"]: d for d in lib.client.get("/api/documents").json()["documents"]}
    assert set(docs) == {"fruit.md", "rust.md"}
    assert all(d["status"] == "COMPLETED" and d["total_chunks"] > 0 for d in docs.values())
    assert {d["doc_id"] for d in read_docs(lib.paths).documents} == {d["id"] for d in docs.values()}
    assert all("[fruit]" in c or "[rust]" in c for c in (lib.service.get_searcher().data[0],))   # title prefix, as uploads have

    assert RAGCreator().build_and_save(source_path=str(src), register=True)                      # idempotent
    assert len(lib.client.get("/api/documents").json()["documents"]) == 2

    r = lib.client.delete(f"/api/documents/{docs['fruit.md']['id']}")                            # manageable from the UI
    assert r.json()["chunks_removed"] >= 1 and r.json()["file_removed"] is False                 # source is outside uploads
    assert [d["title"] for d in lib.service.get_searcher().list_documents()] == ["rust"]


def test_full_rebuild_flags_documents_that_are_no_longer_indexed(lib):
    gone = database.db.add_document("missing.md", "Missing")
    database.db.update_status(gone, "COMPLETED", total_chunks=4)
    src = lib.root / "books"
    src.mkdir()
    (src / "rust.md").write_text(RUST)
    RAGCreator().build_and_save(source_path=str(src), register=True)
    row = database.db.get_document(gone)
    assert row["status"] == "ERROR" and row["error_message"]


def test_build_without_register_keeps_the_old_behaviour(lib):
    src = lib.root / "books"
    src.mkdir()
    (src / "rust.md").write_text(RUST)
    assert RAGCreator().build_and_save(source_path=str(src))
    assert database.db.get_all_documents() == []
    assert read_docs(lib.paths).documents[0]["doc_id"] is None


# ═══════════ 5. chat attachments ═══════════
def test_attachment_goes_to_temp_not_the_library(lib):
    r = lib.client.post("/api/chat/upload_temp", files={"file": ("notes.md", b"hello", "text/markdown")}).json()
    assert r["status"] == "uploaded" and r["original_name"] == "notes.md"
    assert library.is_inside(library.temp_dir(), r["file_path"]) and r["file_path"].endswith(".md")
    assert os.listdir(library.upload_dir()) == []
    # a rebuild only ever sees the library folder
    assert RAGCreator().build_and_save() is False


def test_old_attachments_are_purged(lib):
    old = lib.client.post("/api/chat/upload_temp", files={"file": ("a.txt", b"old")}).json()["file_path"]
    past = time.time() - library.TEMP_MAX_AGE - 60
    os.utime(old, (past, past))
    new = lib.client.post("/api/chat/upload_temp", files={"file": ("b.txt", b"new")}).json()["file_path"]
    assert not os.path.exists(old) and os.path.exists(new)


def test_legacy_attachments_in_the_library_folder_are_not_indexed(lib):
    name = "0d2f6c0e-6a1b-4c3e-9f58-3f0b7c1d2e4a.md"
    with open(os.path.join(library.upload_dir(), name), "w") as f:
        f.write(RUST)
    assert library.is_temp_name(name) and not library.is_temp_name("rust.md")
    assert RAGCreator().build_and_save(register=True) is False
    assert database.db.get_all_documents() == []


def test_ask_only_accepts_attachments_stored_in_temp(lib, monkeypatch):
    secret = lib.root / "secret.env"
    secret.write_text("API_KEY=hunter2")
    for bad in (str(secret), "/etc/passwd", os.path.join(library.temp_dir(), "..", "..", "secret.env")):
        r = lib.client.post("/api/ask", json={"query": "read it", "provider": "p", "temp_file_path": bad})
        assert r.status_code == 200 and "error" in r.json()

    seen = {}

    async def fake_stream(*args):
        seen["path"] = args[5]
        yield {"event": "done", "data": "{}"}

    monkeypatch.setattr(lib.chat, "agent_event_generator", fake_stream)
    good = lib.client.post("/api/chat/upload_temp", files={"file": ("n.txt", b"x")}).json()["file_path"]
    r = lib.client.post("/api/ask", json={"query": "read it", "provider": "p", "temp_file_path": good})
    assert r.status_code == 200 and seen["path"] == good


def test_path_helpers():
    assert library.safe_filename("../../a/b.md") == "b.md" and library.safe_filename("C:\\x\\y.pdf") == "y.pdf"
    assert library.safe_filename("..") is None and library.safe_filename(None) is None
    assert library.safe_filename(".env") == "env"
