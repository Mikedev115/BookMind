import os
from urllib.parse import urlparse


class LlamaCppConfig:
    """ค่าตั้งของ llama-server (llama.cpp) — คุยผ่าน API แบบ OpenAI"""

    def __init__(self):
        self.base_url = os.getenv("LLAMACPP_BASE_URL", "http://127.0.0.1:8080")
        url = urlparse(self.base_url)
        self.scheme = url.scheme or "http"
        self.host = url.hostname or "127.0.0.1"
        self.port = url.port or (443 if self.scheme == "https" else 8080)
        self.path_prefix = url.path.rstrip("/")

        # llama-server ไม่สนใจชื่อโมเดล แต่ API บังคับให้ส่งค่าที่ไม่ว่าง
        self.default_model = os.getenv("LLAMACPP_MODEL", "local")
        self.temperature = float(os.getenv("LLAMACPP_TEMPERATURE", "0.3"))
        self.max_tokens = int(os.getenv("LLAMACPP_MAX_TOKENS", "4096"))

        # โมเดลในเครื่องตอบช้ากว่าคลาวด์ โดยเฉพาะตอน prompt ยาว
        self.timeout = float(os.getenv("LLAMACPP_TIMEOUT", "300"))


llamacpp_config = LlamaCppConfig()
