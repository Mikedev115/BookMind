"""
Provider Routes — จัดการผู้ให้บริการโมเดล (LLM)

  GET    /api/providers                     รายการ provider (ไม่มีคีย์ — มีแค่ has_key)
  POST   /api/providers                     สร้าง/อัปเดต (api_key เป็น write-only)
  DELETE /api/providers/{id}                ลบ (เฉพาะ custom)
  POST   /api/providers/{id}/models/refresh ถาม /models ของ provider แล้วแคช
  POST   /api/providers/{id}/test           ทดสอบการเชื่อมต่อ/คีย์ (ข้อความไทย)
  GET    /api/llm-models                    {provider_id: [model, ...]} ของ provider ที่พร้อมใช้
  GET    /api/llm-default                   {provider, model} ค่าเริ่มต้นของโมเดลตอบ
"""
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from bookmind.providers import local as _local
from bookmind.providers import manager as _manager
from bookmind.providers.registry import API_FORMATS, RegistryError
from bookmind.providers.shared.tool_stream import LLMError

router = APIRouter(prefix="/api", tags=["Providers"])


class ProviderIn(BaseModel):
    id: str
    name: Optional[str] = None
    base_url: Optional[str] = None
    api_format: Optional[str] = None
    api_key: Optional[str] = Field(default=None, repr=False)  # write-only
    clear_key: bool = False
    manual_models: Optional[List[str]] = None
    models: Optional[List[str]] = None  # ชื่อเดียวกับ field ที่ส่งออก — ถือเป็น manual_models
    enabled: Optional[bool] = None


def _mgr():
    # อ่านทุกครั้ง (ไม่จับ reference ตอน import) เพื่อให้เทสต์สลับ manager ได้
    return _manager.llm_manager


def _get_or_404(provider_id: str):
    p = _mgr().registry.get(provider_id)
    if p is None:
        raise HTTPException(status_code=404, detail="ไม่พบ provider นี้")
    return p


@router.get("/providers")
def list_providers():
    return [p.public() for p in _mgr().registry.list()]


@router.post("/providers")
def save_provider(body: ProviderIn):
    manual = body.manual_models if body.manual_models is not None else body.models
    try:
        p = _mgr().registry.save(
            body.id,
            name=body.name,
            base_url=body.base_url,
            api_format=body.api_format,
            api_key=body.api_key,
            clear_key=body.clear_key,
            manual_models=manual,
            enabled=body.enabled,
        )
    except RegistryError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return p.public()


@router.delete("/providers/{provider_id}")
def delete_provider(provider_id: str):
    try:
        _mgr().registry.delete(provider_id)
    except RegistryError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"status": "deleted", "id": provider_id}


@router.post("/providers/{provider_id}/models/refresh")
def refresh_models(provider_id: str):
    p = _get_or_404(provider_id)
    try:
        fetched = _mgr().refresh_models(p.id)
    except LLMError as e:
        raise HTTPException(status_code=502, detail=f"ดึงรายการโมเดลไม่สำเร็จ: {e}")
    return {"fetched": len(fetched), "provider": _mgr().registry.get(p.id).public()}


@router.get("/local-servers")
def local_servers(force: bool = False):
    """สถานะของเซิร์ฟเวอร์ local ทั้งสาม (llama.cpp / Ollama / LM Studio)

    ถามพร้อมกันเพราะแต่ละตัวมี timeout ของตัวเอง — ตัวที่ไม่ได้เปิดต้องไม่ทำให้ตัวอื่นรอ
    force=true = ไม่ใช้แคช 15 วิ (กด "ตรวจใหม่")
    """
    m = _mgr()
    pairs = [(pid, m.registry.get(pid)) for pid in _local.ORDER]
    pairs = [(pid, p) for pid, p in pairs if p is not None]
    if not pairs:
        return []
    with ThreadPoolExecutor(max_workers=len(pairs)) as pool:
        states = list(pool.map(lambda pair: _local.public_state(pair[0], pair[1].base_url, force=force), pairs))
    return states


@router.post("/providers/{provider_id}/test")
def test_provider(provider_id: str):
    _get_or_404(provider_id)
    return _mgr().test_connection(provider_id)


@router.get("/llm-models")
def get_llm_models():
    """{provider_id: [model, ...]} — คงรูปแบบเดิมที่ frontend ใช้"""
    return _mgr().get_all_available_models()


@router.get("/llm-default")
def get_llm_default():
    m = _mgr()
    provider = m.default_provider()
    return {"provider": provider, "model": m.default_model(provider)}


@router.get("/provider-formats")
def get_formats():
    return list(API_FORMATS)
