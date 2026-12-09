"""`bookmind serve` — the one process that owns the index, the web UI and /v1."""
import uvicorn

from bookmind import config


def run(args) -> int:
    host = getattr(args, "host", None) or "127.0.0.1"
    port = int(getattr(args, "port", None) or config.APP_PORT)
    uvicorn.run("bookmind.api.app:app", host=host, port=port, reload=False)
    return 0
