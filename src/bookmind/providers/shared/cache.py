"""
Prompt caching ของแต่ละเจ้า — ยกหลักการมาจาก Aetox (internal/model/{anthropic,openrouter_cache,openai_compatible}.go)

หลักการ: provider เก็บแคชของ "prefix" ของ request (tools → system → ประวัติ) ถ้า prefix ตรงกันทุกไบต์ ส่วนนั้นคิดเงินถูกลง ~90%
  • Anthropic (และ OpenRouter ที่ส่งโมเดล anthropic/*): ต้อง opt-in ด้วย cache_control — ไม่ใส่ = ไม่แคชเลย
  • OpenAI / DeepSeek / Gemini ฯลฯ: แคชอัตโนมัติ ไม่ต้องใส่อะไร (ใส่ marker ที่เจ้านั้นไม่รู้จักมีแต่เสี่ยงโดน reject)
  • OpenAI: prompt_cache_key ช่วยให้คำขอของแชตเดียวกันถูกส่งไปเครื่องที่อุ่นแคชไว้
  • OpenRouter: session_id ตรึง upstream ตั้งแต่ request แรก
ทุกเจ้ารายงานตัวเลข cache hit ต่างรูปแบบกัน → normalize เป็น cached_tokens ที่นี่ที่เดียว
"""
from typing import Any, Dict, Optional
from urllib.parse import urlparse

EPHEMERAL = {"type": "ephemeral"}


def host_of(base_url: str) -> str:
    try:
        return (urlparse(base_url or "").hostname or "").lower()
    except Exception:
        return ""


def is_openai_host(base_url: str) -> bool:
    return host_of(base_url) == "api.openai.com"


def is_openrouter(base_url: str) -> bool:
    return host_of(base_url).endswith("openrouter.ai")


def anthropic_explicit_cache(base_url: str) -> bool:
    """Anthropic ตัวจริงเท่านั้นที่ต้องใช้ marker — เจ้าที่ยืมรูปแบบ Messages (เช่น DeepSeek) แคชเองและไม่รู้จัก field นี้"""
    return host_of(base_url).endswith("anthropic.com")


def openrouter_explicit_cache(base_url: str, model: Optional[str]) -> bool:
    return is_openrouter(base_url) and (model or "").lower().startswith("anthropic/")


def cache_key_of(config) -> Optional[str]:
    key = getattr(config, "cache_key", None) if config else None
    key = (key or "").strip()
    return key[:256] or None


def openai_usage(u: Optional[Dict[str, Any]]) -> Dict[str, int]:
    """OpenAI: prompt_tokens_details.cached_tokens · DeepSeek: prompt_cache_hit_tokens · Responses: input_tokens_details"""
    u = u or {}
    prompt = u.get("prompt_tokens", u.get("input_tokens", 0)) or 0
    completion = u.get("completion_tokens", u.get("output_tokens", 0)) or 0
    details = u.get("prompt_tokens_details") or u.get("input_tokens_details") or {}
    cached = details.get("cached_tokens")
    if cached is None:
        cached = u.get("prompt_cache_hit_tokens", 0)
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": u.get("total_tokens") or (prompt + completion),
        "cached_tokens": int(cached or 0),
    }


def anthropic_usage(u: Optional[Dict[str, Any]]) -> Dict[str, int]:
    """Anthropic แยก input_tokens (สด) / cache_creation / cache_read เป็นตัวบวก ไม่ใช่เซตย่อย — prompt ทั้งหมด = ผลรวม"""
    u = u or {}
    read = int(u.get("cache_read_input_tokens", 0) or 0)
    created = int(u.get("cache_creation_input_tokens", 0) or 0)
    prompt = int(u.get("input_tokens", 0) or 0) + read + created
    completion = int(u.get("output_tokens", 0) or 0)
    return {"prompt_tokens": prompt, "completion_tokens": completion,
            "total_tokens": prompt + completion, "cached_tokens": read}
