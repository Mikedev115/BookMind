"""
The FastAPI application: mount the existing web routes and the /v1 surface for other agents.

The static pages ship inside the package (`bookmind/web/`), so the app works from any
working directory — an installed package has no `web/` folder next to the repository.
"""
import os
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from bookmind import config
from bookmind.api.routes import admin, chat, external, providers, rag_models, tools as tools_routes

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


@asynccontextmanager
async def lifespan(app: FastAPI):
    os.makedirs(os.path.join(config.DATA_DIR, "uploads"), exist_ok=True)
    print(f"🚀 BookMind ready · {config.BASE_DIR} (web + /v1 + POST /mcp)")
    yield


app = FastAPI(
    title="BookMind",
    version="6.0.0",
    description="A tool-calling RAG agent over your library: web UI, /v1 for other agents, MCP",
    lifespan=lifespan,
)

app.include_router(chat.router)
app.include_router(admin.router)
app.include_router(providers.router)
app.include_router(rag_models.router)
app.include_router(tools_routes.router)
app.include_router(external.router)


def _page(name: str):
    return FileResponse(str(WEB_DIR / name))


@app.get("/")
async def get_index():
    return _page("index.html")


@app.get("/settings")
async def get_settings_page():
    return _page("settings.html")


@app.get("/api/about")
async def about():
    """ข้อมูลรุ่นและเครื่อง สำหรับหน้า “เกี่ยวกับและวินิจฉัย” ใน Settings"""
    import platform
    import sys

    import bookmind

    return {
        "version": bookmind.__version__,
        "python": sys.version.split()[0],
        "platform": platform.system(),
        "base_dir": config.BASE_DIR,
    }


@app.get("/providers")
async def get_providers_page():
    """Providers live inside Settings now; old links and bookmarks land on that page."""
    return RedirectResponse(url="/settings#providers", status_code=302)


@app.get("/admin")
async def get_admin_page():
    return _page("admin.html")


app.mount("/static", StaticFiles(directory=str(WEB_DIR / "static")), name="static")


if __name__ == "__main__":
    uvicorn.run("bookmind.api.app:app", host="127.0.0.1", port=config.APP_PORT, reload=False)
