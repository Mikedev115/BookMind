"""Editions of one document: which year it is, and which other files belong to the same subject.

Pure functions only — no index, no models, no database. Rules for Thai years come from
`aetox-th-locale/references/dates.md`: ≥2400 is พ.ศ. (subtract 543), <2400 is already
Gregorian, two-digit years need a marker word (ปี / พ.ศ.) to be read at all, and Thai
digits are converted first. Years are stored as Gregorian everywhere inside the system and
shown as พ.ศ. only at the surface.

The other half is identity: two files are editions of one subject only when their names,
after dropping the year and the noise words, are the same — and never when one says
"เล่ม 2" or is written in another script. A wrong merge hides a real document, so every
guess this module makes is a *proposal* for a person to confirm, never an automatic merge.
"""
from __future__ import annotations

import re
from typing import Optional

TH_DIGITS = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")

_YEAR4 = re.compile(r"(?<!\d)(\d{4})(?!\d)")
_YEAR2 = re.compile(r"(?:ปีที่|ปี|พ\.?\s?ศ\.?|ค\.?\s?ศ\.?)\s*(\d{2})(?!\d)")
_EXT = re.compile(r"\.(pdf|docx?|xlsx?|pptx?|md|markdown|txt|csv|jsonl?)$", re.IGNORECASE)
_PUNCT = re.compile(r"[()\[\]{}_\-–—.,/\\|]+")
# "ฉบับรวมเล่ม" is one consolidated printing of the same law, not another document — its
# words go with the other edition noise, or the two would land in different families.
_NOISE_TH = ("ฉบับรวมเล่ม", "ฉบับ", "รวมเล่ม", "สำเนา", "ล่าสุด", "ปรับปรุง", "แก้ไข")
_NOISE_EN = re.compile(r"\b(revised|revision|edition|version|final|copy|updated?|draft)\b", re.IGNORECASE)
_PART = re.compile(r"(?:เล่มที่|เล่ม|ภาค|ตอนที่|part|vol\.?|volume|book)\s*(\d+)", re.IGNORECASE)
_THAI = re.compile(r"[\u0e00-\u0e7f]")


def ascii_digits(text: str) -> str:
    """Thai digits ๐-๙ to ASCII, so one parser reads every document."""
    return (text or "").translate(TH_DIGITS)


def thai_year(year: Optional[int]) -> Optional[int]:
    """Gregorian year → พ.ศ. for display (None stays None)."""
    return None if year is None else int(year) + 543


def parse_year(text: str) -> Optional[int]:
    """The edition year written in a filename or title, as a Gregorian year (None when unsure).

    Several years in one name (a range, or "2567/2564" as a reference number) resolve to the
    newest — an edition's name carries the year it belongs to, and the newest is that one.
    """
    if not text:
        return None
    raw = ascii_digits(str(text))
    found = []
    for match in _YEAR4.finditer(raw):
        value = int(match.group(1))
        if 2400 <= value <= 2699:
            found.append(value - 543)          # พ.ศ.
        elif 1900 <= value <= 2199:
            found.append(value)                # ค.ศ.
    for match in _YEAR2.finditer(raw):
        yy = int(match.group(1))
        if 0 <= yy <= 69:
            found.append(2500 + yy - 543)      # พ.ศ. 25xx
        elif 70 <= yy <= 99:
            found.append(2400 + yy - 543)      # พ.ศ. 24xx
    return max(found) if found else None


def year_note(year: Optional[int]) -> Optional[str]:
    """The one caveat worth writing down: before 1941 the Thai new year moved in April."""
    if year is not None and year < 1941:
        return "ปีก่อน พ.ศ. 2484 อาจคลาดเคลื่อนหนึ่งปี (การเปลี่ยนวันขึ้นปีใหม่)"
    return None


def part_marker(text: str) -> Optional[str]:
    """"เล่ม 2" / "part 2" — a volume, never an edition of volume 1."""
    match = _PART.search(ascii_digits(str(text or "")))
    return match.group(1) if match else None


def script_of(text: str) -> str:
    """'th' when the name is mostly Thai, else 'latin' — editions never merge across scripts."""
    raw = str(text or "")
    thai = len(_THAI.findall(raw))
    letters = len(re.findall(r"\w", raw, re.UNICODE)) or 1
    return "th" if thai / letters >= 0.2 else "latin"


def normalize_title(text: str) -> str:
    """The name without the parts that change every year (year, ฉบับ, revised, punctuation)."""
    raw = ascii_digits(str(text or ""))
    raw = _EXT.sub("", raw)
    raw = _YEAR4.sub(" ", raw)
    raw = _YEAR2.sub(" ", raw)
    raw = _NOISE_EN.sub(" ", raw)
    for word in _NOISE_TH:
        raw = raw.replace(word, " ")
    raw = _PUNCT.sub(" ", raw)
    return " ".join(raw.casefold().split())


def family_key(title: str) -> str:
    """A key two files must share before anyone may call them editions of one subject.

    It keeps the volume marker and the script on purpose: "คู่มือ เล่ม 2" and "Employee
    Handbook" must never land in the same family as "คู่มือ".
    """
    base = normalize_title(title)
    volume = part_marker(title)
    key = f"{base} #vol{volume}" if volume else base
    return f"{key} [{script_of(title)}]"


def validity_warning(rows) -> Optional[str]:
    """One line when everything that was found is out of date — silence would look like a good answer.

    The caller shows this next to the passages; an external agent passes it on to its own user.
    """
    if not rows:
        return None
    statuses = {str(r.get("edition_status") or "unknown") for r in rows}
    years = [r.get("year") for r in rows if r.get("year")]
    newest = f" (ใหม่สุดที่พบ: พ.ศ. {thai_year(max(years))})" if years else ""
    if statuses == {"expired"}:
        return f"พบเฉพาะฉบับที่หมดอายุแล้ว{newest} — ตรวจสอบว่ายังใช้อยู่หรือไม่"
    if statuses <= {"superseded"}:
        return f"พบเฉพาะฉบับที่ถูกแทนที่แล้ว{newest} — อาจไม่ใช่ฉบับปัจจุบัน"
    return None


def edition_label(gregorian_year: Optional[int], status: str = "unknown") -> Optional[str]:
    """How a source line says which edition it is; None while nobody knows the year."""
    if gregorian_year is None:
        return None
    label = f"ฉบับปี {thai_year(gregorian_year)}"
    if status == "superseded":
        label += " (ถูกแทนที่แล้ว)"
    elif status == "expired":
        label += " (หมดอายุ)"
    elif status == "draft":
        label += " (ฉบับร่าง)"
    return label
