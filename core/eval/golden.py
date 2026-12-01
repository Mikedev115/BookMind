"""
Golden set loader. One JSON object per line:

    {"id":"q01","question":"...","expected_docs":["Atomic Habits"],"expected_terms":["นิสัย"],"note":"..."}

A broken line must say WHICH line is broken — a golden set edited by hand is the one file whose
errors are invisible until the numbers look strange.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List

REQUIRED = ("id", "question", "expected_docs")


def load_golden(path: str) -> List[Dict[str, Any]]:
    cases: List[Dict[str, Any]] = []
    seen = set()
    with open(path, "r", encoding="utf-8") as f:
        for number, line in enumerate(f, start=1):
            text = line.strip()
            if not text or text.startswith("#"):
                continue
            try:
                case = json.loads(text)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path} บรรทัด {number}: JSON ไม่ถูกต้อง — {e.msg} (คอลัมน์ {e.colno})") from None
            if not isinstance(case, dict):
                raise ValueError(f"{path} บรรทัด {number}: ต้องเป็น JSON object หนึ่งก้อน")
            missing = [key for key in REQUIRED if not str(case.get(key) or "").strip()]
            if missing:
                raise ValueError(f"{path} บรรทัด {number}: ขาด field {missing}")
            docs = case.get("expected_docs")
            if not isinstance(docs, list) or not [d for d in docs if str(d).strip()]:
                raise ValueError(f"{path} บรรทัด {number}: expected_docs ต้องเป็น list ที่มีอย่างน้อย 1 ชื่อ")
            case_id = str(case["id"]).strip()
            if case_id in seen:
                raise ValueError(f"{path} บรรทัด {number}: id '{case_id}' ซ้ำ")
            seen.add(case_id)
            case.setdefault("expected_terms", [])
            cases.append(case)
    if not cases:
        raise ValueError(f"{path}: ไม่มีเคสเลย (ไฟล์ว่างหรือทุกบรรทัดเป็น comment)")
    return cases
