"""
Chat Routes — Endpoints for RAG Chat.
"""
# pyrefly: ignore [missing-import]
from fastapi import APIRouter, Request, File, UploadFile
# pyrefly: ignore [missing-import]
from sse_starlette.sse import EventSourceResponse
from bookmind.api.sse_handlers import agent_event_generator
import asyncio
from bookmind.platform import library

router = APIRouter(prefix="/api", tags=["Chat"])

@router.post("/chat/upload_temp")
async def upload_temp_file(file: UploadFile = File(...)):
    """Chat attachment: kept in data/tmp (never in the library folder, so it is never indexed) and purged when old."""
    try:
        await asyncio.to_thread(library.purge_temp)
        file_path = library.new_temp_path(file.filename)

        with open(file_path, "wb") as f:
            f.write(await file.read())

        return {"status": "uploaded", "file_path": file_path, "original_name": file.filename}
    except Exception as e:
        return {"status": "error", "error": str(e)}

def _default_provider_model(provider=None, model=None):
    """Fill provider/model from the provider layer (llm_manager defaults), then DB gen_provider/gen_model."""
    from bookmind.platform.db import db
    try:
        from bookmind.providers.manager import llm_manager
        provider = provider or llm_manager.default_provider()
        model = model or llm_manager.default_model(provider)
    except Exception:
        pass
    provider = provider or db.get_setting("gen_provider") or "llamacpp"
    if not model and provider == db.get_setting("gen_provider"):
        model = db.get_setting("gen_model")
    return provider, (model or None)


@router.post("/ask")
async def ask_endpoint(request: Request):
    """
    Main endpoint: runs the tool-calling agent and streams SSE events
    (chat_id, session_init, status, step_start, token, reasoning, tool_call, tool_result,
    sources, retry, error, cancelled, done).
    Legacy body fields `mode` and `use_hyde` are accepted and ignored.
    """
    body = await request.json()
    query = (body.get("query") or "").strip()
    provider = body.get("provider")
    model = body.get("model")
    chat_id = body.get("chat_id")
    persona_id = body.get("persona_id")
    temp_file_path = body.get("temp_file_path")
    temp_file_name = body.get("temp_file_name")
    if temp_file_path and not library.is_inside(library.temp_dir(), temp_file_path):
        # the path comes from the client: only files this server stored as attachments may be read
        return {"error": "ไฟล์แนบไม่ถูกต้อง กรุณาแนบไฟล์ใหม่"}
    use_web_search = bool(body.get("use_web_search", False))

    from bookmind.platform.db import db
    if not persona_id:
        persona_id = db.get_setting("persona_id", "default")
    provider, model = _default_provider_model(provider, model)

    if not query:
        return {"error": "กรุณาพิมพ์คำถาม"}

    return EventSourceResponse(agent_event_generator(
        query, provider, model, chat_id, persona_id, temp_file_path, temp_file_name, use_web_search,
    ))

@router.get("/chats")
async def list_chats():
    from bookmind.platform.db import db
    return db.get_chats()

@router.get("/chats/{chat_id}/messages")
async def get_messages(chat_id: str):
    from bookmind.platform.db import db
    return db.get_messages(chat_id)

@router.delete("/chats/{chat_id}")
async def delete_chat(chat_id: str):
    from bookmind.platform.db import db
    db.delete_chat(chat_id)
    return {"status": "deleted"}

@router.get("/settings")
async def get_settings():
    from bookmind.platform.db import db
    return db.get_all_settings()

@router.post("/settings")
async def save_settings(request: Request):
    from bookmind.platform.db import db
    data = await request.json()
    for key, value in data.items():
        db.set_setting(key, value)
    return {"status": "saved"}

@router.get("/personas")
async def get_personas():
    """Get list of available personas."""
    from bookmind.persona import persona_service
    return persona_service.get_all_personas()

@router.post("/personas")
async def create_persona(request: Request):
    """Create a new custom persona."""
    from bookmind.persona import persona_service
    data = await request.json()
    
    label = data.get("label", "Custom Persona")
    description = data.get("description", "Custom built persona")
    system_role = data.get("system_role", "")
    tone = data.get("tone", "neutral")
    language = data.get("language", "th")
    temperature = data.get("temperature", 0.5)
    
    if not system_role:
        return {"error": "system_role is required"}
        
    persona_id = persona_service.add_persona(label, description, system_role, tone, language, float(temperature))
    return {"status": "created", "id": persona_id}
