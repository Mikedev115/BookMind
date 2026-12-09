"""Shared helpers for the CLI commands."""
import json
import os
import urllib.error
import urllib.request

DEFAULT_URL = "http://127.0.0.1:8081"


def service_url(args, parser=None) -> str:
    """The URL to use: --url if given, else the local service if it answers, else ""."""
    explicit = getattr(args, "url", None)
    if explicit:
        url = explicit.rstrip("/")
        # urllib would happily read file:// — the CLI only ever talks HTTP
        if not url.lower().startswith(("http://", "https://")):
            raise SystemExit(f"--url ต้องเป็น http:// หรือ https:// เท่านั้น (ได้ {explicit!r})")
        return url
    if healthy(DEFAULT_URL):
        return DEFAULT_URL
    return ""


def healthy(url: str, timeout: float = 1.5) -> bool:
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/health", timeout=timeout) as r:
            return r.status == 200
    except (urllib.error.URLError, OSError, ValueError):
        return False


def get_json(url: str, timeout: float = 30.0):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def post_json(url: str, body, timeout: float = 300.0):
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST")
    req.add_header("Content-Type", "application/json; charset=utf-8")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def fail(message: str) -> int:
    """An error the person reads: one plain Thai line on stderr, no traceback."""
    print(message, file=os.sys.stderr)
    return 1
