"""
Typhoon OCR adapter — Thai/English document OCR over an OpenAI-compatible endpoint.

The model (typhoon-ocr1.5-2b or a later one) is served elsewhere (vLLM, LM Studio, Ollama with
an OpenAI shim); this adapter only talks HTTP, so swapping the model means changing
TYPHOON_OCR_MODEL, not this file. Nothing is loaded into this process, so no VRAM is held here.

    TYPHOON_OCR_BASE_URL  e.g. http://127.0.0.1:8101/v1   (required; unset = adapter unavailable)
    TYPHOON_OCR_MODEL     default "typhoon-ocr"
    TYPHOON_OCR_TIMEOUT   seconds, default 120
"""
from __future__ import annotations

import base64
import os

import httpx

from bookmind.ingest.base import Ocr, package_version
from bookmind.ingest.registry import register_ocr

def _post_json(url: str, payload: dict, timeout: float) -> dict:
    """The only network seam; tests replace it so the adapter is covered without a server."""
    with httpx.Client(timeout=timeout) as client:
        response = client.post(url, json=payload)
        response.raise_for_status()
        return response.json()


PROMPT = ("อ่านเนื้อหาในภาพนี้และคืนเป็น markdown ตามลำดับการอ่าน "
          "คงหัวข้อ ตาราง และรายการไว้ ห้ามอธิบาย ห้ามสรุป ห้ามเติมข้อความที่ไม่มีในภาพ "
          "ถ้าหน้านี้ไม่มีข้อความให้คืนสตริงว่าง")


class TyphoonOcr(Ocr):
    name = "typhoon"
    version = package_version("typhoon-ocr")

    @classmethod
    def available(cls) -> bool:
        return bool(os.getenv("TYPHOON_OCR_BASE_URL", "").strip())

    def describe(self):
        return {"ocr": self.name, "version": self.version,
                "model": os.getenv("TYPHOON_OCR_MODEL", "typhoon-ocr"),
                "base_url": os.getenv("TYPHOON_OCR_BASE_URL", "").rstrip("/")}

    def ocr_image(self, png: bytes) -> str:
        base = os.getenv("TYPHOON_OCR_BASE_URL", "").rstrip("/")
        model = os.getenv("TYPHOON_OCR_MODEL", "typhoon-ocr")
        timeout = float(os.getenv("TYPHOON_OCR_TIMEOUT", "120"))
        data_uri = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
        payload = {
            "model": model,
            "temperature": 0,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": PROMPT},
                {"type": "image_url", "image_url": {"url": data_uri}},
            ]}],
        }
        data = _post_json(f"{base}/chat/completions", payload, timeout)
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            return ""
        if isinstance(content, list):          # some servers answer with content parts
            content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
        return str(content or "").strip()


register_ocr("typhoon", TyphoonOcr)
