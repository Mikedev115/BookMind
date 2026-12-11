"""PyMuPDF's OCR branch: the markdown Typhoon returns becomes heading/table blocks.

A scanned page used to reach the index as one `paragraph` block, so its sections and tables were
lost before chunking. Real PDFs are generated with PyMuPDF and the OCR engine is a fake that
returns what typhoon_ocr is prompted to produce (see the PROMPT in typhoon_ocr.py).
No model, no network, no fixture files.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from bookmind.ingest import to_plain_text
from bookmind.ingest.adapters import pymupdf_parser
from bookmind.ingest.base import Ocr

MARKDOWN = "## หัวข้อสแกน\n\n| a | b |\n| --- | --- |\n| 1 | 2 |"


def make_pdf(tmp_path, text="", name="scan.pdf"):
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


class FakeOcr(Ocr):
    name = "fake"
    version = "0"

    def __init__(self, markdown=MARKDOWN):
        self.markdown = markdown
        self.calls = []

    def ocr_image(self, png):
        self.calls.append(png)
        return self.markdown


# ── the OCR branch keeps the structure OCR read ──────────────
def test_ocr_markdown_becomes_blocks_and_the_page_facts_still_hold(tmp_path):
    pdf = make_pdf(tmp_path)                 # no text at all = a scanned page
    fake = FakeOcr()

    parsed = pymupdf_parser.PyMuPDFParser().parse(str(pdf), ocr=fake)

    headings = [b for b in parsed.blocks if b.kind == "heading"]
    tables = [b for b in parsed.blocks if b.kind == "table"]
    assert len(headings) == 1
    assert len(tables) == 1
    assert len(parsed.blocks) == 2           # heading + table, no leftover paragraph
    assert headings[0].text == "หัวข้อสแกน"
    assert headings[0].level == 2
    assert tables[0].text == "| a | b |\n| 1 | 2 |"      # the separator row is dropped
    assert all(b.page == 1 for b in parsed.blocks)
    assert all(b.meta["ocr"] == "fake" for b in parsed.blocks)

    # the scan is still measurable from the PDF text itself, before OCR
    assert parsed.text_ratio == 0.0
    assert parsed.source["scanned_pages"] == 1
    assert parsed.ocr == "fake"

    # the cache key carries this, so an old paragraph-per-page result is not served again
    assert parsed.parser_version.endswith("+bm2")
    assert fake.calls and fake.calls[0].startswith(b"\x89PNG")


# ── the paths that must not move ─────────────────────────────
def test_pdf_with_text_and_no_ocr_still_matches_the_old_loader(tmp_path):
    pdf = make_pdf(tmp_path, "BookMind parity check " * 8, name="text.pdf")
    parsed = pymupdf_parser.PyMuPDFParser().parse(str(pdf))       # ocr=None

    assert to_plain_text(parsed.blocks) == old_pdf_text(pdf)
    assert [(b.kind, b.page) for b in parsed.blocks] == [("paragraph", 1)]
    assert parsed.text_ratio == 1.0
    assert parsed.ocr is None


def test_plain_mode_never_calls_ocr(tmp_path):
    pdf = make_pdf(tmp_path)
    fake = FakeOcr()
    parsed = pymupdf_parser.PyMuPDFParser().parse(str(pdf), ocr=fake, opts={"plain": True})

    assert fake.calls == []
    assert to_plain_text(parsed.blocks) == old_pdf_text(pdf)
