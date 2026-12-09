"""Edition rules: reading Thai years, and the identity rule that stops wrong merges.

Pure functions and a temp library — no model, no Qdrant server.
Run:  .venv/bin/python -m pytest tests/test_editions.py -q
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bookmind.platform import editions  # noqa: E402


@pytest.mark.parametrize("text,expected", [
    ("คู่มือพนักงาน 2567", 2024),
    ("คู่มือพนักงาน พ.ศ. 2567", 2024),
    ("Employee Handbook 2024", 2024),
    ("รายงานประจำปี ๒๕๖๗", 2024),                 # Thai digits
    ("คู่มือ 2565-2569", 2026),                     # a range resolves to its newest year
    ("ประกาศ 2567/2564", 2024),                     # newest of two references
    ("ปี 65", 2022),                                # two digits need the marker word: 2565
    ("ปีที่ 99", 1956),                             # 2499
    ("เอกสารไม่มีปี", None),
    ("เลข 1234 ไม่ใช่ปี", None),
])
def test_parse_year(text, expected):
    assert editions.parse_year(text) == expected


def test_a_year_before_1941_carries_its_caveat():
    assert editions.parse_year("พ.ศ. 2483") == 1940
    assert editions.year_note(1940) and "2484" in editions.year_note(1940)
    assert editions.year_note(2024) is None


def test_show_as_buddhist_year():
    assert editions.thai_year(2024) == 2567
    assert editions.thai_year(None) is None


def test_editions_of_one_subject_share_a_family():
    assert editions.family_key("คู่มือพนักงาน 2565") == editions.family_key("คู่มือพนักงาน 2567")
    assert editions.family_key("คู่มือพนักงาน (ฉบับปรับปรุง 2567).pdf") == editions.family_key("คู่มือพนักงาน 2565.pdf")


def test_a_volume_is_never_an_edition_of_another_volume():
    one = editions.family_key("คู่มือพนักงาน 2567")
    two = editions.family_key("คู่มือพนักงาน เล่ม 2 2567")
    assert one != two
    assert editions.part_marker("คู่มือพนักงาน เล่ม 2") == "2"
    assert editions.part_marker("Employee handbook part 3") == "3"


def test_another_script_is_never_merged():
    assert editions.family_key("คู่มือพนักงาน 2567") != editions.family_key("Employee Handbook 2567")


def test_edition_label_says_what_a_source_is():
    assert editions.edition_label(2024) == "ฉบับปี 2567"
    assert editions.edition_label(2022, "superseded") == "ฉบับปี 2565 (ถูกแทนที่แล้ว)"
    assert editions.edition_label(2024, "expired") == "ฉบับปี 2567 (หมดอายุ)"
    assert editions.edition_label(None) is None


def test_the_real_names_from_the_government_kb():
    """Two laws of the same subject in different forms must not share a family by accident."""
    act = editions.family_key("พ.ร.บ.การจัดซื้อจัดจ้างและการบริหารพัสดุภาครัฐ พ.ศ. 2560")
    consolidated = editions.family_key("พ.ร.บ.การจัดซื้อจัดจ้างและการบริหารพัสดุภาครัฐ พ.ศ. 2560 (ฉบับรวมเล่ม)")
    other = editions.family_key("พ.ร.บ.วิธีปฏิบัติราชการทางปกครอง พ.ศ. 2539")
    assert act == consolidated          # same law, one consolidated printing
    assert act != other
