"""
Key Manager — Round-robin API key rotation.
Distributes API calls across multiple keys to avoid rate limits.

keys ของแต่ละ provider มาจาก core/llm/registry.py (คีย์ที่บันทึกไว้ หรือ env <PROVIDER_ID>_API_KEYS)
รองรับหลายคีย์คั่นด้วยคอมม่า — ใช้ทีละคีย์วนไปเรื่อย ๆ
"""
import itertools
import threading
from typing import Iterable, List, Optional


def split_keys(raw: str | Iterable[str] | None) -> List[str]:
    """แปลง "k1, k2" (หรือ list) เป็น list ของคีย์ที่ไม่ว่าง ตัดซ้ำโดยคงลำดับ"""
    if raw is None:
        return []
    items = raw.replace("\n", ",").split(",") if isinstance(raw, str) else list(raw)
    seen, out = set(), []
    for k in items:
        k = str(k).strip().strip('"').strip("'")
        if k and k not in seen:
            seen.add(k)
            out.append(k)
    return out


class KeyManager:
    """Manages a pool of API keys with thread-safe round-robin rotation."""

    def __init__(self, api_keys: List[str], service_name: str = ""):
        self.keys = list(api_keys or [])
        self.service_name = service_name
        self._lock = threading.Lock()
        self._key_cycler = itertools.cycle(self.keys)

    @property
    def count(self) -> int:
        return len(self.keys)

    def get_key(self) -> Optional[str]:
        """Get the next API key in rotation. Returns None if no keys available."""
        if not self.keys:
            return None
        with self._lock:
            return next(self._key_cycler)
