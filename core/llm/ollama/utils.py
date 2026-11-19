import http.client
from urllib.parse import urlparse

from core.llm.ollama.config import ollama_config


def check_ollama_health() -> bool:
    """Check if Ollama service is running."""
    try:
        url = urlparse(ollama_config.base_url)
        conn = http.client.HTTPConnection(url.hostname, url.port or 11434, timeout=2)
        conn.request("GET", "/api/tags")
        return conn.getresponse().status == 200
    except Exception:
        return False
