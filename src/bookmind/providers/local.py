"""
ตรวจเซิร์ฟเวอร์โมเดลที่อยู่ในเครื่อง (llama.cpp / Ollama / LM Studio) — ใช้โดยหน้า /providers

ที่มา: gateway/local_llm.py ของ Ajarn-Kongkul/thai-gov-kb (probe + แยกเหตุที่ใช้ไม่ได้ + กรองโมเดลที่ไม่ใช่ตัวแชต)

หลักการ: ต่อ TCP ก่อน (เร็ว) เพื่อแยก "ไม่มีอะไรฟังพอร์ตนี้" ออกจาก "ฟังอยู่แต่ไม่ตอบ" แล้วจึงถามเส้นสุขภาพ
ที่บอกจำนวนโมเดล — ผลถูกแคช TTL สั้น ๆ เพราะหน้าผู้ให้บริการถามซ้ำทุกครั้งที่โหลด
"""
import json
import os
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional

DIAL_TIMEOUT = 0.5    # ต่อ TCP — เครื่องเดียวกันตอบในระดับมิลลิวินาที, Windows ใช้ ~1 วิกว่าจะบอกว่าปิด
ANSWER_TIMEOUT = 2.0  # เส้นสุขภาพต้องเร็ว: หน้ารายการรอผลนี้ตอนเปิด
TTL = float(os.getenv("LOCAL_PROBE_TTL") or 15)

# ตั้งชื่อที่บอกบทบาท: โมเดลพวกนี้ตอบแชตไม่ได้ ห้ามถูกเลือกเป็นตัวตอบ
ROLE_MARKERS = ("embed", "rerank", "whisper", "tts", "bge-", "e5-", "minilm")

LOCAL_PROVIDERS: Dict[str, Dict[str, Any]] = {
    "ollama": {
        "name": "Ollama",
        "health": "/api/tags",
        "hint": "ติดตั้งจาก ollama.com แล้วสั่ง `ollama pull qwen3:4b`",
        "site": "https://ollama.com",
        "logo": "ollama",
    },
    "llamacpp": {
        "name": "llama.cpp",
        "health": "/v1/models",
        "hint": "สั่ง `llama-server -m <ไฟล์.gguf> --jinja -c 32768 --port 8080`",
        "site": "https://github.com/ggml-org/llama.cpp",
        "logo": "llamacpp",
    },
    "lmstudio": {
        "name": "LM Studio",
        "health": "/v1/models",
        "hint": "เปิด LM Studio › Developer › Start Server (หรือ `lms server start`)",
        "site": "https://lmstudio.ai",
        "logo": "lmstudio",
    },
}
ORDER = ("llamacpp", "ollama", "lmstudio")

_CACHE: Dict[tuple, tuple] = {}
_SHOW: Dict[tuple, dict] = {}
_LOCK = threading.Lock()


def is_local(provider_id: str) -> bool:
    return provider_id in LOCAL_PROVIDERS


def health_url(provider_id: str, base_url: str) -> str:
    """เส้นสุขภาพของโปรแกรมนั้น — base ของ LM Studio มี /v1 อยู่แล้ว จึงไม่ต่อซ้ำ"""
    base = root(base_url)
    health = LOCAL_PROVIDERS[provider_id]["health"]
    if provider_id == "lmstudio" and base.endswith("/v1"):
        health = "/models"
    return base + health


def root(base_url: str) -> str:
    return str(base_url or "").strip().rstrip("/")


# Connection: close — เซิร์ฟเวอร์แบบ single-thread จะค้างรอ request ถัดไปบน connection เดิม
# ทำให้ตัวที่ตอบอยู่จริงถูกอ่านว่า "ค้าง" ทั้งที่ไม่ค้าง
_HEADERS = {"Accept": "application/json", "Connection": "close"}


def _get(url: str, timeout: float) -> Any:
    req = urllib.request.Request(url, headers=_HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _post(url: str, payload: dict, timeout: float) -> Any:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={**_HEADERS, "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _dial(base_url: str) -> bool:
    """ต่อ TCP อย่างเดียว — แยก 'ไม่มีใครฟังพอร์ตนี้' ออกจาก 'ฟังอยู่แต่ไม่ตอบ'"""
    u = urllib.parse.urlparse(base_url)
    host, port = u.hostname, u.port or (443 if u.scheme == "https" else 80)
    if not host:
        return False
    try:
        with socket.create_connection((host, port), timeout=DIAL_TIMEOUT):
            return True
    except OSError:
        return False


def role_only(name: str) -> bool:
    n = str(name or "").lower()
    return any(m in n for m in ROLE_MARKERS)


def _ollama_show(base: str, name: str, digest: str) -> dict:
    """capabilities + context_length จาก /api/show — แคชตาม digest (ดึงรุ่นใหม่ชื่อเดิม = ถามใหม่)"""
    k = (base, name, digest)
    with _LOCK:
        if k in _SHOW:
            return _SHOW[k]
    out = {"caps": None, "ctx": 0}
    try:
        d = _post(base + "/api/show", {"model": name}, ANSWER_TIMEOUT)
        caps = d.get("capabilities")
        out["caps"] = [str(c) for c in caps] if isinstance(caps, list) else None
        for kk, v in (d.get("model_info") or {}).items():
            if str(kk).endswith(".context_length") and isinstance(v, (int, float)):
                out["ctx"] = max(out["ctx"], int(v))
    except Exception:
        pass  # รุ่นเก่าไม่มี capabilities — ตัดสินจากชื่อแทน
    with _LOCK:
        _SHOW[k] = out
    return out


def _models_ollama(base: str, body: dict) -> List[dict]:
    out = []
    for m in body.get("models") or []:
        if not isinstance(m, dict):
            continue
        name = str(m.get("name") or m.get("model") or "").strip()
        if not name:
            continue
        info = _ollama_show(base, name, str(m.get("digest") or ""))
        caps = info["caps"]
        emb = ("embedding" in caps and "completion" not in caps) if caps else role_only(name)
        out.append({
            "id": name,
            "chat": not emb,
            "embedding": emb,
            "tools": ("tools" in caps) if caps else None,
            "size": int(m.get("size") or 0),
            "ctx": info["ctx"],
            "family": str((m.get("details") or {}).get("family") or ""),
        })
    return out


def _models_openai(base: str, body: dict, provider_id: str) -> List[dict]:
    types: Dict[str, str] = {}
    if provider_id == "lmstudio":
        # /api/v0/models ของ LM Studio บอก type: llm / vlm / embeddings
        try:
            for m in (_get(base + "/api/v0/models", ANSWER_TIMEOUT).get("data") or []):
                if isinstance(m, dict) and m.get("id"):
                    types[str(m["id"])] = str(m.get("type") or "")
        except Exception:
            pass
    out = []
    for m in body.get("data") or []:
        if not isinstance(m, dict) or not m.get("id"):
            continue
        mid = str(m["id"])
        t = types.get(mid, "")
        emb = (t == "embeddings") if t else role_only(mid)
        out.append({"id": mid, "chat": not emb, "embedding": emb, "tools": None,
                    "size": 0, "ctx": 0, "family": ""})
    return out


def probe(provider_id: str, base_url: str, force: bool = False) -> dict:
    """ผลตรวจหนึ่งโปรแกรม — ไม่โยน exception

    reason: 'absent' (ไม่มีอะไรฟังพอร์ต) · 'stuck' (มีคนจองแต่ไม่ตอบ) · 'other' (โปรแกรมอื่นตอบแทน)
    ป้ายบนหน้าจอแยกตาม reason เพราะวิธีแก้คนละอย่าง
    """
    if not is_local(provider_id):
        return {"id": provider_id, "running": False, "models": [], "error": "ไม่ใช่เซิร์ฟเวอร์ในเครื่อง"}
    base = root(base_url)
    key = (provider_id, base)
    now = time.time()
    with _LOCK:
        hit = _CACHE.get(key)
    if hit and not force and now - hit[0] < TTL:
        return hit[1]
    t0 = time.time()
    res = {"id": provider_id, "name": LOCAL_PROVIDERS[provider_id]["name"], "base_url": base,
           "running": False, "stuck": False, "reason": "", "models": [], "error": "", "ms": 0,
           "checked_at": time.strftime("%H:%M:%S")}
    if not _dial(base):
        res["reason"] = "absent"
        res["error"] = "ไม่พบโปรแกรมที่ที่อยู่นี้ (ยังไม่ได้เปิด หรือพอร์ตไม่ตรง)"
    else:
        try:
            body = _get(health_url(provider_id, base), ANSWER_TIMEOUT)
            if provider_id == "ollama":
                ok = isinstance(body, dict) and isinstance(body.get("models"), list)
            else:
                ok = isinstance(body, dict) and isinstance(body.get("data"), list)
            if not ok:
                raise ValueError("shape")
            res["models"] = _models_ollama(base, body) if provider_id == "ollama" else _models_openai(base, body, provider_id)
            res["running"] = True
        except (socket.timeout, TimeoutError):
            res["stuck"] = True
            res["reason"] = "stuck"
            res["error"] = "มีโปรแกรมจองพอร์ตนี้อยู่แต่ไม่ตอบภายในเวลา (ค้าง หรือเป็นโปรแกรมอื่น)"
        except (ValueError, urllib.error.HTTPError):
            # เจอจริง: พอร์ตหนึ่งเป็น dev server ของเว็บอื่น ตอบ HTML 200 — ต้องดูรูป JSON ไม่ใช่แค่สถานะ
            res["reason"] = "other"
            res["error"] = "พอร์ตนี้เป็นโปรแกรมอื่น — ไม่ได้ตอบแบบ " + LOCAL_PROVIDERS[provider_id]["name"]
        except Exception as e:
            res["error"] = f"ถามรายการโมเดลไม่สำเร็จ ({type(e).__name__})"
    res["ms"] = int((time.time() - t0) * 1000)
    with _LOCK:
        _CACHE[key] = (time.time(), res)
    return res


def forget(provider_id: Optional[str] = None) -> None:
    """ล้างแคช — เปลี่ยนที่อยู่แล้วต้องเห็นผลทันที ไม่รอ TTL"""
    with _LOCK:
        if provider_id is None:
            _CACHE.clear()
            return
        for k in [k for k in _CACHE if k[0] == provider_id]:
            _CACHE.pop(k, None)


def chat_models(state: dict) -> List[dict]:
    """โมเดลที่ตอบแชตได้ (ไม่ใช่ตัวฝังเวกเตอร์)"""
    return [m for m in (state.get("models") or []) if m.get("chat")]


def pick_model(state: dict, wanted: str = "") -> str:
    """โมเดลที่จะใช้: ที่ตั้งไว้ (ถ้ายังติดตั้งอยู่) > ตัวแรกที่รับเครื่องมือ > ตัวแรก — ไม่เลือกตัวฝังเวกเตอร์"""
    models = chat_models(state)
    ids = [m["id"] for m in models]
    w = str(wanted or "").strip()
    if w and (w in ids or w + ":latest" in ids):
        return w if w in ids else w + ":latest"
    tooled = [m for m in models if m.get("tools") is not False]
    return (tooled or models)[0]["id"] if (tooled or models) else ""


def public_state(provider_id: str, base_url: str, force: bool = False) -> dict:
    """ผลตรวจแบบที่ส่งออก API ได้: ตัดรายละเอียดที่ UI ไม่ใช้ แต่คง chat/tools ไว้ให้เลือกโมเดล"""
    st = probe(provider_id, base_url, force=force)
    meta = LOCAL_PROVIDERS[provider_id]
    return {
        **st,
        "hint": meta["hint"],
        "site": meta["site"],
        "logo": meta["logo"],
        "models": st.get("models") or [],
    }
