"""
Tesseract adapter — CPU-only fallback when no OCR server is running.

    TESSERACT_LANG   default "tha+eng" (needs the Thai traineddata installed)

Both the binary and pytesseract must be present; `available()` checks the binary too, because
pytesseract installs happily on a machine without tesseract and only fails at call time.
"""
from __future__ import annotations

import importlib.util
import os
import shutil
from io import BytesIO

from bookmind.ingest.base import Ocr
from bookmind.ingest.registry import register_ocr


class TesseractOcr(Ocr):
    name = "tesseract"
    version = "system"

    @classmethod
    def available(cls) -> bool:
        return (shutil.which("tesseract") is not None
                and importlib.util.find_spec("pytesseract") is not None
                and importlib.util.find_spec("PIL") is not None)

    def describe(self):
        return {"ocr": self.name, "version": self.version,
                "lang": os.getenv("TESSERACT_LANG", "tha+eng")}

    def ocr_image(self, png: bytes) -> str:
        import pytesseract
        from PIL import Image

        with Image.open(BytesIO(png)) as image:
            text = pytesseract.image_to_string(image, lang=os.getenv("TESSERACT_LANG", "tha+eng"))
        return (text or "").strip()


register_ocr("tesseract", TesseractOcr)
