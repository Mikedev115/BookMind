"""Docling document dict -> blocks: reading order, kinds, pages, heading levels, toc, tables.

The fixture is hand-built (the shape `DoclingDocument.export_to_dict()` produces in docling
2.155.0), so the mapping is covered with the library absent and without a file.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from bookmind.ingest.docling_document import blocks_from_docling, table_to_markdown

BBOX = {"l": 56.0, "t": 782.0, "r": 191.166, "b": 757.3, "coord_origin": "BOTTOMLEFT"}


def cell(row, col, text, header=False):
    return {"start_row_offset_idx": row, "end_row_offset_idx": row + 1,
            "start_col_offset_idx": col, "end_col_offset_idx": col + 1,
            "text": text, "column_header": header, "row_header": False,
            "row_section": False, "fillable": False, "row_span": 1, "col_span": 1}


DOCUMENT = {
    "name": "sample",
    "body": {"self_ref": "#/body", "children": [
        {"$ref": "#/texts/0"},      # title
        {"$ref": "#/texts/1"},      # section_header, level 2
        {"$ref": "#/texts/2"},      # text
        {"$ref": "#/groups/0"},     # list group -> two list items
        {"$ref": "#/tables/0"},
        {"$ref": "#/pictures/0"},   # picture, caption is its child
        {"$ref": "#/texts/5"},      # formula
    ]},
    "groups": [{"self_ref": "#/groups/0", "label": "list", "name": "list", "children": [
        {"$ref": "#/texts/3"}, {"$ref": "#/texts/4"}]}],
    "texts": [
        {"self_ref": "#/texts/0", "label": "title", "text": "บทที่ 1 นิสัย",
         "prov": [{"page_no": 1, "bbox": BBOX, "charspan": [0, 12]}]},
        {"self_ref": "#/texts/1", "label": "section_header", "text": "1.1 ทำไมนิสัยสำคัญ",
         "level": 2, "prov": [{"page_no": 1, "bbox": BBOX}]},
        {"self_ref": "#/texts/2", "label": "text", "text": "ย่อหน้าแรกของบท",
         "prov": [{"page_no": 2, "bbox": BBOX}]},
        {"self_ref": "#/texts/3", "label": "list_item", "text": "ข้อหนึ่ง",
         "prov": [{"page_no": 2, "bbox": BBOX}]},
        {"self_ref": "#/texts/4", "label": "list_item", "text": "ข้อสอง",
         "prov": [{"page_no": 2, "bbox": BBOX}]},
        {"self_ref": "#/texts/5", "label": "formula", "text": "E = mc^{2}",
         "prov": [{"page_no": 3, "bbox": BBOX}]},
        {"self_ref": "#/texts/6", "label": "caption", "text": "รูปที่ 1 โครงสร้าง",
         "prov": [{"page_no": 3, "bbox": BBOX}]},
    ],
    "tables": [{
        "self_ref": "#/tables/0", "label": "table",
        "prov": [{"page_no": 2, "bbox": BBOX}],
        "data": {"num_rows": 2, "num_cols": 2, "table_cells": [
            cell(0, 0, "หัวข้อ", header=True),
            cell(0, 1, "ค่า", header=True),
            cell(1, 0, "ก"),
        ]},
    }],
    "pictures": [{
        "self_ref": "#/pictures/0", "label": "picture",
        "prov": [{"page_no": 3, "bbox": BBOX}],
        "children": [{"$ref": "#/texts/6"}],
        "captions": [{"$ref": "#/texts/6"}],
    }],
}


def test_reading_order_follows_the_body_tree():
    blocks, _toc = blocks_from_docling(DOCUMENT)
    assert [b.kind for b in blocks] == [
        "heading", "heading", "paragraph", "list", "list", "table", "figure", "caption", "paragraph"]
    assert [b.text for b in blocks[:3]] == ["บทที่ 1 นิสัย", "1.1 ทำไมนิสัยสำคัญ", "ย่อหน้าแรกของบท"]
    assert blocks[3].text == "ข้อหนึ่ง" and blocks[4].text == "ข้อสอง"   # through the group


def test_heading_levels_pages_and_bbox():
    blocks, _toc = blocks_from_docling(DOCUMENT)
    assert blocks[0].level == 1                     # title is always level 1
    assert blocks[1].level == 2                     # section_header keeps docling's level
    assert blocks[2].level == 0
    assert [b.page for b in blocks] == [1, 1, 2, 2, 2, 2, 3, 3, 3]
    assert blocks[0].bbox == (56.0, 782.0, 191.166, 757.3)


def test_toc_points_at_the_heading_blocks():
    blocks, toc = blocks_from_docling(DOCUMENT)
    assert [(t["level"], t["title"], t["page"], t["block"]) for t in toc] == [
        (1, "บทที่ 1 นิสัย", 1, 0), (2, "1.1 ทำไมนิสัยสำคัญ", 1, 1)]
    assert all(blocks[t["block"]].kind == "heading" for t in toc)


def test_table_becomes_a_markdown_table_with_a_header_row():
    blocks, _toc = blocks_from_docling(DOCUMENT)
    table = [b for b in blocks if b.kind == "table"][0]
    assert table.text.splitlines() == ["| หัวข้อ | ค่า |", "| --- | --- |", "| ก |  |"]
    assert table.page == 2


def test_formula_stays_a_paragraph_with_latex():
    blocks, _toc = blocks_from_docling(DOCUMENT)
    formula = [b for b in blocks if b.meta.get("formula")][0]
    assert formula.kind == "paragraph"
    assert formula.text == "E = mc^{2}"
    assert formula.page == 3


def test_picture_caption_is_not_taken_twice():
    blocks, _toc = blocks_from_docling(DOCUMENT)
    figure = [b for b in blocks if b.kind == "figure"][0]
    captions = [b for b in blocks if b.kind == "caption"]
    assert figure.text == ""                        # the caption is a child, so it is its own block
    assert len(captions) == 1 and captions[0].text == "รูปที่ 1 โครงสร้าง"


def test_unknown_label_is_a_paragraph_and_unknown_ref_is_skipped():
    document = {
        "body": {"children": [{"$ref": "#/texts/0"}, {"$ref": "#/texts/9"}, {"$ref": "#/texts/1"}]},
        "texts": [
            {"self_ref": "#/texts/0", "label": "mystery_label", "text": "ข้อความ"},
            {"self_ref": "#/texts/1", "label": "text", "text": "   "},
        ],
    }
    blocks, toc = blocks_from_docling(document)
    assert [(b.kind, b.text) for b in blocks] == [("paragraph", "ข้อความ")]
    assert toc == []


def test_empty_document_gives_nothing():
    assert blocks_from_docling({}) == ([], [])


def test_table_markdown_escapes_pipes_and_ignores_missing_header_marks():
    markdown = table_to_markdown({"num_rows": 2, "num_cols": 2, "table_cells": [
        cell(0, 0, "a|b"), cell(0, 1, "c"), cell(1, 0, "d")]})
    assert markdown.splitlines() == ["| a\\|b | c |", "| --- | --- |", "| d |  |"]
