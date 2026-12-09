"""
Ollama — ใช้ OpenAI-compatible endpoint ของ Ollama (/v1) ผ่าน generic OpenAIChatClient
คงของเดิมไว้: auto-discovery ของ host (localhost → WSL gateway → nameserver → docker host)
"""
import http.client
import os
import subprocess
import time
from typing import List, Optional
from urllib.parse import urlparse

from bookmind.providers.ollama.config import ollama_config
from bookmind.providers.openai_chat.client import OpenAIChatClient

_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", ""}


_cache: dict = {}  # port -> (host หรือ None, เวลา) — ผลที่ "หาไม่เจอ" จำไว้สั้น ๆ กันหน่วงทุกครั้งที่ Ollama ปิดอยู่
_MISS_TTL = 30.0


def discover_host(port: int) -> Optional[str]:
    """หา host ที่ Ollama ตอบจริง (เครื่องนี้, Windows host จาก WSL, Docker host) — จำผลไว้ต่อ port"""
    hit = _cache.get(port)
    if hit and (hit[0] is not None or time.time() - hit[1] < _MISS_TTL):
        return hit[0]

    candidates = ["localhost", "127.0.0.1"]
    try:  # Windows host IP จาก WSL
        gw_ip = subprocess.check_output(
            "ip route show | grep default | awk '{print $3}'", shell=True, stderr=subprocess.DEVNULL, timeout=3
        ).decode().strip()
        if gw_ip:
            candidates.append(gw_ip)
    except Exception:
        pass
    try:
        if os.path.exists("/etc/resolv.conf"):
            with open("/etc/resolv.conf", "r") as f:
                for line in f:
                    if line.strip().startswith("nameserver"):
                        ns_ip = line.split()[1].strip()
                        if ns_ip not in ("8.8.8.8", "1.1.1.1", "8.8.4.4") and ns_ip not in candidates:
                            candidates.append(ns_ip)
    except Exception:
        pass
    candidates.append("host.docker.internal")

    for host in candidates:
        try:
            conn = http.client.HTTPConnection(host, port, timeout=1.0)
            conn.request("GET", "/api/tags")
            if conn.getresponse().status == 200:
                _cache[port] = (host, time.time())
                return host
        except Exception:
            continue
    return None


def resolve_ollama_base(base_url: Optional[str] = None) -> str:
    """base_url (root ของ Ollama) -> URL ของ OpenAI-compat (…/v1) พร้อมค้นหา host อัตโนมัติถ้าเป็นเครื่องนี้"""
    raw = (base_url or ollama_config.base_url or "http://localhost:11434").rstrip("/")
    if raw.endswith("/v1"):
        raw = raw[:-3]
    url = urlparse(raw)
    if (url.hostname or "") in _LOCAL_HOSTS:
        port = url.port or 11434
        found = discover_host(port)
        if found:
            raw = f"{url.scheme or 'http'}://{found}:{port}{url.path.rstrip('/')}"
    return raw + "/v1"


class OllamaClient(OpenAIChatClient):
    def __init__(self, provider_id: str = "ollama", base_url: Optional[str] = None, **kwargs):
        kwargs.setdefault("default_temperature", ollama_config.temperature)
        kwargs.setdefault("default_max_tokens", ollama_config.max_tokens)
        super().__init__(provider_id, resolve_ollama_base(base_url), **kwargs)

    def fetch_models(self) -> List[str]:
        # Ollama รวมโมเดล embedding ไว้ในรายการเดียวกัน — ใช้ตอบข้อความไม่ได้
        return [m for m in super().fetch_models() if "embed" not in m.lower() and "bert" not in m.lower()]
