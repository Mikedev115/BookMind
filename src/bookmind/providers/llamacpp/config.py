import os
from urllib.parse import urlparse


class LlamaCppConfig:
    """ค่าตั้งของ llama-server (llama.cpp) — คุยผ่าน API แบบ OpenAI"""

    def __init__(self):
        self.set_base_url(os.getenv("LLAMACPP_BASE_URL", "http://127.0.0.1:8080"))

        # llama-server ไม่สนใจชื่อโมเดล แต่ API บังคับให้ส่งค่าที่ไม่ว่าง
        self.default_model = os.getenv("LLAMACPP_MODEL", "local")
        self.temperature = float(os.getenv("LLAMACPP_TEMPERATURE", "0.3"))
        self.max_tokens = int(os.getenv("LLAMACPP_MAX_TOKENS", "4096"))

        # โมเดลในเครื่องตอบช้ากว่าคลาวด์ โดยเฉพาะตอน prompt ยาว
        self.timeout = float(os.getenv("LLAMACPP_TIMEOUT", "300"))

        # Tool calling: auto = ลอง native (/v1 tools ต้องเปิด llama-server --jinja) แล้วถอยไปโปรโตคอลสำรอง
        #               true = บังคับ native, false = ใช้โปรโตคอลสำรองเสมอ
        self.native_tools = os.getenv("LLAMACPP_NATIVE_TOOLS", "auto").strip().lower()

        # โหมดคิดของโมเดลตระกูล Qwen3 (chat_template_kwargs.enable_thinking)
        # true/false = ส่งค่าไปกำหนด, ว่าง = ปล่อยตาม template ของโมเดล
        self.enable_thinking = os.getenv("LLAMACPP_ENABLE_THINKING", "false").strip().lower()


    def set_base_url(self, base_url: str):
        self.base_url = base_url
        url = urlparse(self.base_url)
        self.scheme = url.scheme or "http"
        self.host = url.hostname or "127.0.0.1"
        self.port = url.port or (443 if self.scheme == "https" else 8080)
        self.path_prefix = url.path.rstrip("/")

    def with_base_url(self, base_url: str) -> "LlamaCppConfig":
        """สำเนา config ที่ชี้ไป base_url อื่น (provider ที่ผู้ใช้แก้ที่อยู่ใน registry)"""
        import copy
        clone = copy.copy(self)
        clone.set_base_url(base_url)
        return clone


llamacpp_config = LlamaCppConfig()
