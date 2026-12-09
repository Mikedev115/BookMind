"""
Provider registry — ทะเบียนผู้ให้บริการโมเดล (LLM) แบบเดียวกับหน้า "เพิ่มปลายทางใหม่" ของ Aetox

ผู้ให้บริการ 1 ราย = id · ชื่อ · base_url · api_format · คีย์ (หลายตัวหมุนเวียนได้) · รายการโมเดล · enabled · builtin
เก็บใน SQLite (ตาราง `providers` ใน core/database.py)

ชั้น LLM นี้เป็นอิสระ ไม่ผูกกับโมเดล/การตั้งค่าส่วนอื่นของแอป (โมเดลตอบคำถามตั้งแยกเดี่ยว ๆ)

── เพิ่ม vendor ใหม่ ──
  • ไม่ต้องแก้โค้ด: เปิดหน้า /providers แล้วเพิ่ม custom provider (id, base_url, api_format, key) — หรือ POST /api/providers
  • อยากให้เป็นค่าสำเร็จรูป (มากับระบบ): เพิ่ม 1 รายการใน PRESETS ด้านล่าง (ไฟล์นี้ที่เดียว)
  • คีย์: เก็บต่อ provider ผ่านหน้าเว็บ หรือ env <PROVIDER_ID>_API_KEYS (id ที่มี - แปลงเป็น _) คั่นหลายคีย์ด้วย ,
  • โมเดล: ไม่ต้องใส่ — ถาม /models ของ provider ตอนใช้งานแล้วแคช; พิมพ์ id ที่ไม่อยู่ในรายการก็ส่งไปตามนั้น
"""
import json
import os
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from dotenv import load_dotenv

from bookmind.platform.key_manager import KeyManager, split_keys

load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), ".env"))

API_FORMATS = ("openai-chat", "openai-responses", "anthropic-messages")
ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9-]{0,39}$")
MODELS_CACHE_TTL = 6 * 3600  # วินาที — แคชรายการโมเดลที่ถามจาก provider


# ──────────────────────────────────────────────
#   base_url   : str หรือ callable (อ่าน env ตอนใช้)
#   client     : ชนิด client พิเศษ ("llamacpp" | "ollama") — ไม่ระบุ = ตาม api_format
#   local      : เซิร์ฟเวอร์ในเครื่อง — ถาม /models สดทุกครั้ง ไม่รอแคช 6 ชม.
#   requires_key : ต้องมีคีย์ถึงจะถือว่า "พร้อมใช้"
#   model_filter : regex ของ id ที่ตัดทิ้งจากรายการ /models (เช่น embedding)
#   headers    : header เพิ่มเติม (callable)
#
# PRESETS = เฉพาะเซิร์ฟเวอร์ local สามเจ้า (ไม่ต้องใช้คีย์ เปิดแอปแล้วใช้ได้เลย) ค่ายภายนอก
# (OpenAI, Anthropic, Gemini, Groq, OpenRouter ฯลฯ) ไม่มากับระบบ — ผู้ใช้เพิ่มเองที่หน้า /providers
# ด้วย Base URL + รูปแบบ API. ที่อยู่ในรายการนี้ถูก seed กลับมาทุกครั้ง; แถวที่ถอดออกจะถูกลบตอน seed
# ──────────────────────────────────────────────
def _env(name: str, default: str) -> Callable[[], str]:
    return lambda: os.getenv(name, default)


PRESETS: Dict[str, Dict[str, Any]] = {
    "llamacpp": {
        "name": "llama.cpp (llama-server ในเครื่อง)",
        "base_url": _env("LLAMACPP_BASE_URL", "http://127.0.0.1:8080"),
        "api_format": "openai-chat",
        "client": "llamacpp",
        "requires_key": False,
        "logo": "llamacpp",
        "default_model_floor": lambda: os.getenv("LLAMACPP_MODEL", "local"),
    },
    "ollama": {
        "name": "Ollama (ในเครื่อง)",
        "base_url": _env("OLLAMA_BASE_URL", "http://localhost:11434"),
        "api_format": "openai-chat",
        "client": "ollama",
        "requires_key": False,
        "logo": "ollama",
    },
    "lmstudio": {
        "name": "LM Studio (ในเครื่อง)",
        "base_url": _env("LMSTUDIO_BASE_URL", "http://localhost:1234/v1"),
        "api_format": "openai-chat",
        "requires_key": False,
        "local": True,
        "logo": "lmstudio",
    },
}


def _preset_value(preset: Dict[str, Any], field_name: str, default: Any = "") -> Any:
    v = preset.get(field_name, default)
    return v() if callable(v) and field_name in ("base_url", "default_model_floor") else v


def env_key_name(provider_id: str) -> str:
    return re.sub(r"[^A-Z0-9]", "_", provider_id.upper()) + "_API_KEYS"


def _loads_list(raw: Optional[str]) -> List[str]:
    if not raw:
        return []
    try:
        val = json.loads(raw)
        return [str(x) for x in val] if isinstance(val, list) else []
    except Exception:
        return []


def _clean_models(items) -> List[str]:
    out: List[str] = []
    for m in items or []:
        m = str(m).strip()
        if m and m not in out:
            out.append(m)
    return out


class RegistryError(ValueError):
    """ข้อมูลที่ผู้ใช้กรอกไม่ถูกต้อง — message เป็นภาษาไทย แสดงให้คนอ่านได้"""


@dataclass
class Provider:
    id: str
    name: str
    base_url: str
    api_format: str
    enabled: bool = True
    builtin: bool = False
    fetched_models: List[str] = field(default_factory=list)
    manual_models: List[str] = field(default_factory=list)
    models_fetched_at: float = 0.0
    _keys: List[str] = field(default_factory=list, repr=False)       # คีย์ที่บันทึกไว้ (ห้ามออก API)
    _env_keys: List[str] = field(default_factory=list, repr=False)   # คีย์จาก env

    @property
    def preset(self) -> Dict[str, Any]:
        return PRESETS.get(self.id, {}) if self.builtin else {}

    @property
    def keys(self) -> List[str]:
        return self._keys or self._env_keys

    @property
    def has_key(self) -> bool:
        return bool(self.keys)

    @property
    def requires_key(self) -> bool:
        return bool(self.preset.get("requires_key", False))

    @property
    def available(self) -> bool:
        return self.enabled and (self.has_key or not self.requires_key)

    @property
    def models(self) -> List[str]:
        return _clean_models(list(self.manual_models) + list(self.fetched_models))

    def public(self) -> Dict[str, Any]:
        """รูปแบบที่ส่งออก HTTP API — ไม่มีคีย์เด็ดขาด"""
        return {
            "id": self.id,
            "name": self.name,
            "base_url": self.base_url,
            "api_format": self.api_format,
            "has_key": self.has_key,
            "key_count": len(self.keys),
            "key_source": "stored" if self._keys else ("env" if self._env_keys else None),
            "requires_key": self.requires_key,
            "models": self.models,
            "manual_models": list(self.manual_models),
            "fetched_models": list(self.fetched_models),
            "models_fetched_at": self.models_fetched_at or None,
            "enabled": self.enabled,
            "builtin": self.builtin,
            # โลโก้แบรนด์ของเซิร์ฟเวอร์ local (ไฟล์อยู่ที่ web/static/logos/<logo>.svg) — ค่ายอื่นไม่มี
            "logo": (self.preset.get("logo") or None) if self.builtin else None,
            "available": self.available,
        }


class ProviderRegistry:
    def __init__(self, db=None):
        self._db = db
        self._lock = threading.RLock()
        self._key_managers: Dict[str, KeyManager] = {}
        self._seeded = False

    @property
    def db(self):
        if self._db is None:
            from bookmind.platform.db import db  # import ช้า: ใช้แค่ที่เก็บข้อมูล (SQLite)
            self._db = db
        return self._db

    # ── seeding ──
    def ensure_seeded(self):
        with self._lock:
            if self._seeded:
                return
            for pid, preset in PRESETS.items():
                self.db.insert_provider_row(
                    pid,
                    ignore_existing=True,
                    name=preset["name"],
                    base_url="",  # ว่าง = ใช้ค่าสำเร็จรูป (อ่านจาก env ตอนใช้)
                    api_format=preset["api_format"],
                    api_keys="",
                    models="[]",
                    manual_models="[]",
                    models_fetched_at=0,
                    enabled=1,
                    builtin=1,
                )
            # ค่ายที่เคยมากับระบบแต่ถูกถอดออกจาก PRESETS ต้องไม่ค้างเป็นแถวเปล่า:
            # แถวเดิมมี base_url ว่าง (seed เก็บแค่ชื่อ) — ถ้าไม่ลบจะกลายเป็น provider ที่กดใช้ไม่ได้
            for row in self.db.list_provider_rows():
                if row.get("builtin") and row["id"] not in PRESETS:
                    self.db.delete_provider_row(row["id"])
            self._seeded = True

    # ── read ──
    def _from_row(self, row: Dict[str, Any]) -> Provider:
        pid = row["id"]
        builtin = bool(row.get("builtin"))
        preset = PRESETS.get(pid, {}) if builtin else {}
        base_url = (row.get("base_url") or "").strip() or _preset_value(preset, "base_url", "")
        return Provider(
            id=pid,
            name=(row.get("name") or "").strip() or preset.get("name") or pid,
            base_url=base_url,
            api_format=row.get("api_format") or preset.get("api_format") or "openai-chat",
            enabled=bool(row.get("enabled", 1)),
            builtin=builtin,
            fetched_models=_loads_list(row.get("models")),
            manual_models=_loads_list(row.get("manual_models")),
            models_fetched_at=float(row.get("models_fetched_at") or 0),
            _keys=split_keys(row.get("api_keys")),
            _env_keys=split_keys(os.getenv(env_key_name(pid))),
        )

    def list(self) -> List[Provider]:
        self.ensure_seeded()
        order = {pid: i for i, pid in enumerate(PRESETS)}
        rows = sorted(self.db.list_provider_rows(), key=lambda r: (0, order.get(r["id"], 99)) if r.get("builtin") else (1, 0))
        return [self._from_row(r) for r in rows]

    def get(self, provider_id: str) -> Optional[Provider]:
        self.ensure_seeded()
        pid = str(provider_id or "").strip().lower()
        row = self.db.get_provider_row(pid)
        return self._from_row(row) if row else None

    # ── write ──
    def save(
        self,
        provider_id: str,
        *,
        name: Optional[str] = None,
        base_url: Optional[str] = None,
        api_format: Optional[str] = None,
        api_key: Optional[str] = None,       # None = คงของเดิม · ค่า = แทนที่ (คั่น , ได้หลายคีย์)
        clear_key: bool = False,
        manual_models: Optional[List[str]] = None,
        enabled: Optional[bool] = None,
    ) -> Provider:
        """สร้างหรืออัปเดต — โยน RegistryError (ข้อความไทย) เมื่อข้อมูลไม่ถูกต้อง"""
        self.ensure_seeded()
        pid = str(provider_id or "").strip().lower()
        if not ID_PATTERN.match(pid):
            raise RegistryError("Provider ID ใช้ได้เฉพาะ a-z, 0-9 และ - (ขึ้นต้นด้วยตัวอักษรหรือตัวเลข ไม่เกิน 40 ตัว)")
        existing = self.get(pid)
        if api_format is not None and api_format not in API_FORMATS:
            raise RegistryError("รูปแบบ API ต้องเป็น openai-chat, openai-responses หรือ anthropic-messages")
        if base_url is not None:
            base_url = base_url.strip().rstrip("/")
            if not re.match(r"^https?://[^\s/]+", base_url):
                raise RegistryError("Base URL ต้องขึ้นต้นด้วย http:// หรือ https://")

        with self._lock:
            if existing is None:
                if not base_url:
                    raise RegistryError("ต้องระบุ Base URL")
                self.db.insert_provider_row(
                    pid,
                    name=(name or "").strip(),
                    base_url=base_url,
                    api_format=api_format or "openai-chat",
                    api_keys=",".join(split_keys(api_key)) if api_key else "",
                    models="[]",
                    manual_models=json.dumps(_clean_models(manual_models), ensure_ascii=False),
                    models_fetched_at=0,
                    enabled=1 if enabled is None else int(bool(enabled)),
                    builtin=0,
                )
            else:
                fields: Dict[str, Any] = {}
                if name is not None:
                    fields["name"] = name.strip()
                if base_url is not None:
                    default = _preset_value(existing.preset, "base_url", "") if existing.builtin else ""
                    fields["base_url"] = "" if (existing.builtin and base_url == str(default).rstrip("/")) else base_url
                    if base_url != existing.base_url:
                        fields["models"], fields["models_fetched_at"] = "[]", 0  # ที่อยู่เปลี่ยน → แคชเก่าใช้ไม่ได้
                if api_format is not None and not (existing.builtin and existing.preset.get("client")):
                    fields["api_format"] = api_format
                if clear_key:
                    fields["api_keys"] = ""
                elif api_key:
                    fields["api_keys"] = ",".join(split_keys(api_key))
                if manual_models is not None:
                    fields["manual_models"] = json.dumps(_clean_models(manual_models), ensure_ascii=False)
                if enabled is not None:
                    fields["enabled"] = int(bool(enabled))
                self.db.update_provider_row(pid, **fields)
            self._key_managers.pop(pid, None)
        return self.get(pid)

    def delete(self, provider_id: str) -> bool:
        p = self.get(provider_id)
        if p is None:
            raise RegistryError("ไม่พบ provider นี้")
        if p.builtin:
            raise RegistryError("ลบ provider ที่มากับระบบไม่ได้ (ปิดการใช้งานแทนได้)")
        with self._lock:
            self.db.delete_provider_row(p.id)
            self._key_managers.pop(p.id, None)
        return True

    def set_fetched_models(self, provider_id: str, models: List[str]):
        self.ensure_seeded()
        self.db.update_provider_row(
            provider_id.lower(),
            models=json.dumps(_clean_models(models), ensure_ascii=False),
            models_fetched_at=time.time(),
        )

    # ── runtime helpers ──
    def key_manager(self, provider: Provider) -> Optional[KeyManager]:
        """KeyManager ของ provider (คงตัวเดิมตราบที่คีย์ไม่เปลี่ยน เพื่อให้ round-robin ต่อเนื่อง)"""
        keys = provider.keys
        if not keys:
            return None
        with self._lock:
            km = self._key_managers.get(provider.id)
            if km is None or km.keys != keys:
                km = KeyManager(keys, provider.id)
                self._key_managers[provider.id] = km
            return km

    def default_model(self, provider: Provider) -> Optional[str]:
        """โมเดลเริ่มต้นของ provider: env <ID>_MODEL → รายการแรกที่รู้ → (ไม่มี = None, ให้ผู้เรียกไปถาม /models)"""
        env_model = os.getenv(re.sub(r"[^A-Z0-9]", "_", provider.id.upper()) + "_MODEL", "").strip()
        if env_model:
            return env_model
        models = provider.models
        if models:
            return models[0]
        floor = provider.preset.get("default_model_floor")
        return floor() if floor else None

    def models_stale(self, provider: Provider) -> bool:
        return not provider.fetched_models or (time.time() - provider.models_fetched_at) > MODELS_CACHE_TTL


registry = ProviderRegistry()
