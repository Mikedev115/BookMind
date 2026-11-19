"""
Admin Routes — Endpoints for Document Management.
"""
import asyncio
import os
import shutil
from fastapi import APIRouter, UploadFile, File, Form, BackgroundTasks
from fastapi.responses import JSONResponse
from core import library
from core.database import db
from core.ingestor import Ingestor
from services.chat_service import chat_service

router = APIRouter(prefix="/api", tags=["Admin"])

_ingestor = None


def get_ingestor() -> Ingestor:
    """สร้าง ingestor ตอนใช้จริง — ไม่แตะ searcher/โมเดลตอน import และไม่ต้องมี index มาก่อน (อัปโหลดครั้งแรก)"""
    global _ingestor
    if _ingestor is None:
        _ingestor = Ingestor(reload_index=chat_service.reload_searcher)
    return _ingestor

@router.get("/documents")
async def get_documents():
    """List all documents and their ingestion status."""
    docs = db.get_all_documents()
    return {"documents": docs}

@router.post("/upload")
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    book_title: str = Form(None),
    category: str = Form(None)
):
    """Upload a document file and register it in the database."""
    file_path, file_existed, doc_id = None, False, None
    try:
        filename = library.safe_filename(file.filename)   # never trust a client path ("../x" etc.)
        if not filename:
            return JSONResponse(status_code=400, content={"success": False, "message": "ชื่อไฟล์ไม่ถูกต้อง"})
        upload_dir = library.upload_dir()
        os.makedirs(upload_dir, exist_ok=True)
        file_path = os.path.join(upload_dir, filename)
        file_existed = os.path.exists(file_path)

        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # Register in DB
        doc_id = db.add_document(
            filename=filename,
            book_title=book_title,
            category=category
        )

        # Trigger ingestion in background
        background_tasks.add_task(
            get_ingestor().process_document,
            doc_id,
            file_path,
            book_title,
            category
        )

        return {
            "success": True,
            "message": f"อัปโหลดไฟล์ {filename} เรียบร้อย ระบบกำลังประมวลผลเบื้องหลัง",
            "doc_id": doc_id
        }
    except Exception as e:
        # do not leave a 'pending' row or an orphan file behind
        if doc_id is not None:
            db.delete_document(doc_id)
        if file_path and not file_existed and os.path.isfile(file_path):
            os.remove(file_path)
        return JSONResponse(
            status_code=500,
            content={"success": False, "message": f"Error: {str(e)}"}
        )

@router.post("/retry/{doc_id}")
async def retry_upload(doc_id: int, background_tasks: BackgroundTasks):
    doc = db.get_document(doc_id)
    if not doc:
        return {"success": False, "message": "ไม่พบเอกสาร"}

    # Reconstruct path from filename
    upload_dir = library.upload_dir()
    file_path = os.path.join(upload_dir, doc['filename'])

    # Check if file still exists
    if not library.is_inside(upload_dir, file_path) or not os.path.isfile(file_path):
        return {"success": False, "message": "ไม่พบไฟล์ต้นฉบับบน Server"}

    # processing again must replace the old chunks, not add a second copy
    await asyncio.to_thread(get_ingestor().creator.remove_document, doc_id)

    background_tasks.add_task(
        get_ingestor().process_document,
        doc_id,
        file_path,
        doc['book_title'],
        doc['category']
    )
    return {"success": True, "message": "กำลังเริ่มประมวลผลใหม่"}

@router.delete("/documents/{doc_id}")
async def delete_document(doc_id: int):
    """Delete a document: its chunks in the index, its source file and its database row."""
    try:
        result = await get_ingestor().delete_document(doc_id)
        if result is None:
            return JSONResponse(status_code=404, content={"success": False, "message": "ไม่พบเอกสาร"})
        return {"success": True, "message": "ลบข้อมูลสำเร็จ", **result}
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"success": False, "message": f"Error: {str(e)}"}
        )
