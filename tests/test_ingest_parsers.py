"""Ingestion slots: registry, parse cache, router fallback, PyMuPDF parity, docling/typhoon seams.

No model, no network, no fixture files: PDFs are generated with PyMuPDF, docling's converter and
the OCR HTTP call are replaced at their seam.
"""
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from bookmind import config
from bookmind.ingest.loader import DocumentLoader
from bookmind.ingest import Block, Ocr, ParsedDocument, Parser, parse, to_plain_text
from bookmind.ingest import cache as parse_cache
from bookmind.ingest.adapters import docling_parser, pymupdf_parser, tesseract_ocr, typhoon_ocr
from bookmind.ingest.registry import (available_parsers, create_ocr, create_parser, register_parser)
from bookmind.ingest.router import docling_handles, needs_ocr, parse_file, pick_parser


def make_pdf(tmp_path, text="BookMind parity check", name="sample.pdf"):
    import pymupdf
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    if text:
        # a textbox wraps; insert_text clips at the page edge and silently drops the rest
        page.insert_textbox(pymupdf.Rect(72, 72, 523, 760), text, fontsize=12)
    path = tmp_path / name
    doc.save(str(path))
    doc.close()
    return path


def old_pdf_text(path):
    """What core/document_loader._load_pdf did before the parser slot."""
    import pymupdf
    with pymupdf.open(str(path)) as doc:
        return "".join(page.get_text() + "\n" for page in doc)


@pytest.fixture()
def isolated_storage(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "STORAGE_DIR", str(tmp_path / "storage"))
    return tmp_path / "storage"


# ── registry ─────────────────────────────────
def test_builtin_parsers_are_registered():
    names = {entry["name"] for entry in available_parsers()}
    assert {"pymupdf", "docling"} <= names


def test_available_parsers_describe_themselves_without_raising():
    entry = {e["name"]: e for e in available_parsers()}["pymupdf"]
    assert entry["available"] is True
    assert isinstance(entry["version"], str) and entry["version"]
    assert ".pdf" in entry["extensions"]


def test_unknown_parser_lists_what_is_registered():
    with pytest.raises(LookupError) as err:
        create_parser("surely-not-a-parser")
    assert "pymupdf" in str(err.value)


def test_a_registered_parser_can_be_created_by_name():
    class FakeParser(Parser):
        name = "fake-test"
        version = "1"
        extensions = (".pdf",)

        def parse(self, path, *, ocr=None, opts=None):
            return ParsedDocument(blocks=[Block(text="fake")], parser=self.name)

    register_parser("fake-test", FakeParser, FakeParser.extensions)
    assert create_parser("fake-test").parse("x").blocks[0].text == "fake"


# ── pymupdf adapter: parity + facts ──────────────
def test_pymupdf_plain_matches_the_old_loader(tmp_path):
    pdf = make_pdf(tmp_path)
    parsed = pymupdf_parser.PyMuPDFParser().parse(str(pdf), opts={"plain": True})
    assert to_plain_text(parsed.blocks) == old_pdf_text(pdf)
    assert DocumentLoader._load_pdf(str(pdf), "T")[0]["content"] == old_pdf_text(pdf)


def test_chunks_from_a_pdf_are_identical_to_the_old_text_path(tmp_path):
    """P1's done-test: switching PDF reading to the parser slot must not move a single chunk."""
    from bookmind.rag.creator import TextChunker

    pdf = make_pdf(tmp_path, "ย่อหน้าหนึ่งของหนังสือที่ยาวพอจะถูกตัดเป็นหลายช่วง " * 12)
    chunker = TextChunker()
    old_chunks = chunker.chunk(old_pdf_text(pdf), metadata_prefix="[T]")
    parsed = parse(str(pdf), use_cache=False)
    new_chunks = chunker.chunk(to_plain_text(parsed.blocks), metadata_prefix="[T]")
    assert new_chunks == old_chunks


def test_provenance_meta_keeps_only_documents_in_the_index():
    from bookmind.rag.index_meta import ChunkDocs
    from bookmind.rag.creator import RAGCreator

    creator = RAGCreator.__new__(RAGCreator)          # meta bookkeeping needs no embedder
    creator.parse_provenance = {"A": {"parser": "docling"}, "Deleted": {"parser": "pymupdf"}}
    docs = ChunkDocs()
    docs.append(2, 1, "A", None)
    meta = creator._documents_meta(docs, {"Old": {"parser": "pymupdf"}, "A": {"parser": "old"}})
    assert set(meta) == {"A"}
    assert meta["A"]["parser"] == "docling"           # new parse wins over the old entry


def test_probe_reports_text_pages(tmp_path):
    # a page counts as "has text" only above TEXT_PAGE_MIN characters (100) — the threshold
    # that keeps a title page from looking like a readable page and a scan from passing as one
    long_text = "BookMind keeps a personal library searchable and cites every passage. " * 3
    text_pdf = make_pdf(tmp_path, long_text, "text.pdf")
    blank_pdf = make_pdf(tmp_path, "", "blank.pdf")
    assert pymupdf_parser.probe_pdf(str(text_pdf))["text_ratio"] == 1.0
    assert pymupdf_parser.probe_pdf(str(blank_pdf))["text_ratio"] == 0.0


def test_needs_ocr_flags_an_image_only_pdf(tmp_path):
    parsed = pymupdf_parser.PyMuPDFParser().parse(str(make_pdf(tmp_path, "")), opts={"plain": False})
    assert needs_ocr(parsed) is True


# ── parse cache ──────────────────────────────────
def test_cache_key_separates_opts_and_ocr():
    base = parse_cache.cache_key("a" * 64, "pymupdf", "1.24", {})
    assert base != parse_cache.cache_key("a" * 64, "pymupdf", "1.24", {"plain": True})
    assert base != parse_cache.cache_key("a" * 64, "pymupdf", "1.24", {}, "typhoon", "1.5")
    assert base.startswith("a" * 16)


def test_cache_roundtrip_and_corrupt_entry(isolated_storage):
    doc = ParsedDocument(blocks=[Block(text="สวัสดี")], parser="pymupdf", parser_version="1")
    key = parse_cache.cache_key("b" * 64, "pymupdf", "1", {})
    assert parse_cache.save(key, doc) is not None
    loaded = parse_cache.load(key)
    assert loaded.blocks[0].text == "สวัสดี"

    with open(parse_cache._path(key), "w", encoding="utf-8") as f:
        f.write("{not json")
    assert parse_cache.load(key) is None          # a broken entry is a miss, never an exception


def test_second_parse_comes_from_the_cache(tmp_path, isolated_storage, monkeypatch):
    pdf = make_pdf(tmp_path)
    calls = {"load": 0}
    real_load = parse_cache.load

    def counted(key):
        calls["load"] += 1
        return real_load(key)

    monkeypatch.setattr(parse_cache, "load", counted)
    first = parse(str(pdf))
    second = parse(str(pdf))
    assert calls["load"] == 2
    assert [b.text for b in first.blocks] == [b.text for b in second.blocks]
    assert os.listdir(parse_cache.cache_dir())      # something was actually stored


def test_clear_removes_only_that_file(isolated_storage):
    sha_a, sha_b = "c" * 64, "d" * 64
    parse_cache.save(parse_cache.cache_key(sha_a, "pymupdf", "1", {}), ParsedDocument())
    parse_cache.save(parse_cache.cache_key(sha_b, "pymupdf", "1", {}), ParsedDocument())
    assert parse_cache.clear(sha_a) == 1
    assert os.listdir(parse_cache.cache_dir())


# ── router ───────────────────────────────────────
def test_router_falls_back_when_the_configured_parser_is_unknown(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PDF_PARSER", "nope")
    monkeypatch.setattr(config, "PDF_FALLBACK", "pymupdf")
    assert pick_parser(str(make_pdf(tmp_path))).name == "pymupdf"


def test_auto_mode_uses_pymupdf_for_a_text_pdf(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PDF_PARSER", "auto")
    monkeypatch.setattr(config, "PDF_PARSER_FOR_SCAN", "pymupdf")
    assert pick_parser(str(make_pdf(tmp_path))).name == "pymupdf"


# ── docling: document bridge, library not installed ─────────
def _docling_document():
    return {
        "body": {"children": [{"$ref": "#/texts/0"}, {"$ref": "#/texts/1"}]},
        "texts": [
            {"self_ref": "#/texts/0", "label": "section_header", "level": 1, "text": "บทที่ 1",
             "prov": [{"page_no": 1, "bbox": {"l": 0, "t": 10, "r": 100, "b": 0}}]},
            {"self_ref": "#/texts/1", "label": "text", "text": "เนื้อความ",
             "prov": [{"page_no": 2}]},
        ],
    }


def test_docling_reads_pages_and_bbox_from_the_document(monkeypatch):
    monkeypatch.setattr(docling_parser, "_convert_document",
                        lambda path: (_docling_document(), 4))
    doc = docling_parser.DoclingParser().parse("x.pdf")
    assert [b.kind for b in doc.blocks] == ["heading", "paragraph"]
    assert doc.blocks[0].page == 1
    assert doc.blocks[0].bbox == (0.0, 10.0, 100.0, 0.0)
    assert doc.blocks[1].page == 2
    assert doc.toc[0]["title"] == "บทที่ 1" and doc.toc[0]["block"] == 0
    assert doc.pages == 4
    assert doc.text_ratio == 0.5          # 2 of 4 pages carry text, not a fixed 1.0
    assert doc.parser == "docling"
    assert doc.parser_version.endswith("+bm2")


def test_docling_text_ratio_is_zero_without_text(monkeypatch):
    monkeypatch.setattr(docling_parser, "_convert_document", lambda path: ({"body": {}}, 3))
    assert docling_parser.DoclingParser().parse("x.pdf").text_ratio == 0.0


def test_cache_key_changes_with_the_docling_bridge_version():
    sha = "e" * 64
    old = parse_cache.cache_key(sha, "docling", "2.155.0", {})
    new = parse_cache.cache_key(sha, "docling", "2.155.0+bm2", {})
    assert old != new


def test_docling_handles_the_structured_formats(monkeypatch):
    monkeypatch.setitem(config.__dict__, "DOCLING_FORMATS", True)
    monkeypatch.setattr(docling_parser.DoclingParser, "available", classmethod(lambda cls: True))
    for name in ("a.docx", "b.PPTX", "c.xlsx", "d.html", "e.htm", "f.epub"):
        assert docling_handles(name) is True, name
    assert docling_handles("a.pdf") is False       # the PDF slot owns .pdf
    assert docling_handles("a.txt") is False


def test_docling_handles_respects_the_flag_and_availability(monkeypatch):
    monkeypatch.setitem(config.__dict__, "DOCLING_FORMATS", True)
    monkeypatch.setattr(docling_parser.DoclingParser, "available", classmethod(lambda cls: True))
    monkeypatch.setitem(config.__dict__, "DOCLING_FORMATS", False)
    assert docling_handles("a.docx") is False
    monkeypatch.setitem(config.__dict__, "DOCLING_FORMATS", True)
    monkeypatch.setattr(docling_parser.DoclingParser, "available", classmethod(lambda cls: False))
    assert docling_handles("a.docx") is False


def test_docling_refuses_plain_mode():
    with pytest.raises(ValueError):
        docling_parser.DoclingParser().parse("x.pdf", opts={"plain": True})


# ── which engine OCR was actually used ───────────
class _FakeOcr(Ocr):
    name = "fake-ocr"
    version = "1"

    def ocr_image(self, png):
        return "ข้อความจาก OCR"


def test_docling_parse_does_not_claim_the_ocr_engine(monkeypatch):
    """docling OCRs with its own pipeline; the engine the router hands it is never used."""
    monkeypatch.setattr(docling_parser, "_convert_document", lambda path: (_docling_document(), 2))
    doc = docling_parser.DoclingParser().parse("x.docx", ocr=_FakeOcr())
    assert doc.ocr is None


def test_router_does_not_claim_ocr_for_a_parser_that_ignores_it(tmp_path):
    class NoOcrParser(Parser):
        name = "fake-no-ocr"
        version = "1"
        extensions = (".foo",)
        uses_ocr = False

        def parse(self, path, *, ocr=None, opts=None):
            return ParsedDocument(blocks=[Block(text="โครงสร้าง", kind="heading", level=1)],
                                  parser=self.name)

    register_parser("fake-no-ocr", NoOcrParser, NoOcrParser.extensions)
    path = tmp_path / "a.foo"
    path.write_text("x", encoding="utf-8")
    doc = parse_file(str(path), parser="fake-no-ocr", ocr=_FakeOcr(), use_cache=False)
    assert doc.ocr is None


def test_pymupdf_still_records_the_ocr_engine_it_used(tmp_path):
    """The fix must not silence the real report: a scanned PDF read by OCR keeps its engine."""
    pdf = make_pdf(tmp_path, "", "scan.pdf")
    doc = parse_file(str(pdf), parser="pymupdf", ocr=_FakeOcr(), use_cache=False)
    assert doc.ocr == "fake-ocr"
    assert any(b.meta.get("ocr") == "fake-ocr" for b in doc.blocks)


# ── typhoon ocr ──────────────────────────────────
def test_typhoon_posts_the_page_as_a_data_uri(monkeypatch):
    monkeypatch.setenv("TYPHOON_OCR_BASE_URL", "http://127.0.0.1:8101/v1")
    sent = {}

    def fake_post(url, payload, timeout):
        sent.update(url=url, payload=payload, timeout=timeout)
        return {"choices": [{"message": {"content": "  # หัวข้อ\nข้อความ  "}}]}

    monkeypatch.setattr(typhoon_ocr, "_post_json", fake_post)
    assert typhoon_ocr.TyphoonOcr.available() is True
    assert typhoon_ocr.TyphoonOcr().ocr_image(b"\x89PNG") == "# หัวข้อ\nข้อความ"
    assert sent["url"].endswith("/chat/completions")
    image = sent["payload"]["messages"][0]["content"][1]["image_url"]["url"]
    assert image.startswith("data:image/png;base64,")


def test_typhoon_is_unavailable_without_an_endpoint(monkeypatch):
    monkeypatch.delenv("TYPHOON_OCR_BASE_URL", raising=False)
    assert typhoon_ocr.TyphoonOcr.available() is False
    assert create_ocr("typhoon") is None


def test_ocr_none_means_no_engine(monkeypatch):
    monkeypatch.setattr(config, "OCR_ENGINE", "none")
    assert create_ocr() is None


def test_tesseract_availability_is_a_bool():
    assert isinstance(tesseract_ocr.TesseractOcr.available(), bool)
