"""Markdown <-> blocks: the structure a markdown-only parser (docling, a VLM OCR) gives us.

These are pure functions, so the mapping is covered without docling installed and without a file.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from bookmind.ingest.markdown import blocks_from_markdown, to_markdown, to_plain_text, toc_from_blocks

SAMPLE = """# บทที่ 1 นิสัย

ย่อหน้าแรกของบท
ยังอยู่ในย่อหน้าเดียวกัน

## 1.1 ทำไมนิสัยสำคัญ

| นิสัย | ผล |
| --- | --- |
| อ่านหนังสือ | ความรู้ |

- ข้อหนึ่ง
- ข้อสอง

```
code block
```
"""


def test_heading_levels_and_paragraphs():
    blocks = blocks_from_markdown(SAMPLE)
    kinds = [b.kind for b in blocks]
    assert kinds[0] == "heading" and blocks[0].level == 1
    assert kinds[1] == "paragraph"
    assert "ยังอยู่ในย่อหน้าเดียวกัน" in blocks[1].text      # blank line ends a paragraph, not a line
    assert any(b.kind == "heading" and b.level == 2 for b in blocks)


def test_table_keeps_rows_and_drops_separator():
    table = [b for b in blocks_from_markdown(SAMPLE) if b.kind == "table"][0]
    assert table.text.count("|") >= 6
    assert "---" not in table.text
    assert "อ่านหนังสือ" in table.text


def test_list_and_code_are_their_own_blocks():
    blocks = blocks_from_markdown(SAMPLE)
    assert any(b.kind == "list" and "ข้อสอง" in b.text for b in blocks)
    assert any(b.kind == "code" and b.text.strip() == "code block" for b in blocks)


def test_toc_points_at_the_heading_blocks():
    blocks = blocks_from_markdown(SAMPLE)
    toc = toc_from_blocks(blocks)
    assert [t["title"] for t in toc] == ["บทที่ 1 นิสัย", "1.1 ทำไมนิสัยสำคัญ"]
    assert all(blocks[t["block"]].kind == "heading" for t in toc)


def test_to_markdown_puts_headings_back():
    blocks = blocks_from_markdown(SAMPLE)
    md = to_markdown(blocks)
    assert md.startswith("# บทที่ 1 นิสัย")
    assert "## 1.1 ทำไมนิสัยสำคัญ" in md
    assert "```" in md


def test_to_plain_text_is_one_newline_per_block():
    blocks = blocks_from_markdown("# หัวข้อ\n\nย่อหน้า")
    assert to_plain_text(blocks) == "หัวข้อ\nย่อหน้า\n"


def test_empty_markdown_gives_no_blocks():
    assert blocks_from_markdown("") == []
    assert blocks_from_markdown("\n\n   \n") == []
