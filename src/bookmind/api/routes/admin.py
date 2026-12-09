"""
Admin Routes — Endpoints for Document Management.
"""
import asyncio
import os
import shutil
from fastapi import APIRouter, UploadFile, File, Form, BackgroundTasks, Body
from fastapi.responses import JSONResponse
from bookmind.platform import editions, library
from bookmind.platform.db import db
from bookmind.ingest import available_parsers
from bookmind.ingest import cache as parse_cache
from bookmind.ingest.ingestor import Ingestor
from bookmind.api.chat_service import chat_service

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
    """List all documents with their ingestion state and their edition facts.

    `status` is the ingestion state (pending/PROCESSING/COMPLETED/ERROR/DUPLICATE);
    `edition_status` is the edition state (current/superseded/expired/draft/unknown/duplicate).
    """
    docs = db.get_all_documents()
    for doc in docs:
        doc["edition_label"] = editions.edition_label(doc.get("edition_year"),
                                                       str(doc.get("edition_status") or "unknown"))
    return {"documents": docs}

@router.post("/upload")
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    book_title: str = Form(None),
    category: str = Form(None),
    year: str = Form(None),
):
    """Upload a document file and register it in the database.

    `year` is the edition year typed by the person (พ.ศ. or ค.ศ., Thai digits fine). When it is
    missing the ingest layer reads the year from the file name — and leaves it unknown rather than
    guessing.
    """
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
            category=category,
            edition_year=editions.parse_year(year) if year else None,
        )

        # Trigger ingestion in background
        background_tasks.add_task(
            get_ingestor().process_document,
            doc_id,
            file_path,
            book_title,
            category
        )

        row = db.get_document(doc_id) or {}
        # The duplicate / new-edition verdict needs the parsed text, so it lands on the row
        # (`GET /api/documents` → status + edition_status) instead of in this response.
        return {
            "success": True,
            "message": f"อัปโหลดไฟล์ {filename} เรียบร้อย ระบบกำลังประมวลผลเบื้องหลัง",
            "doc_id": doc_id,
            "status": "pending",
            "edition_year": row.get("edition_year"),
            "family": editions.family_key(book_title or os.path.splitext(filename)[0]),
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

@router.post("/documents/{doc_id}/reparse")
async def reparse_document(doc_id: int, background_tasks: BackgroundTasks, payload: dict = Body(default=None)):
    """Read one document again — optionally with another parser — without touching the other documents.

    The document's cached parse is dropped first, so choosing the same parser after a bad run
    actually re-reads the file instead of serving the cached result.
    """
    doc = db.get_document(doc_id)
    if not doc:
        return JSONResponse(status_code=404, content={"success": False, "message": "ไม่พบเอกสาร"})

    parser = str((payload or {}).get("parser") or "").strip().lower() or None
    ocr = str((payload or {}).get("ocr") or "").strip().lower() or None
    if parser:
        known = {entry["name"] for entry in available_parsers() if entry.get("available")}
        if parser not in known:
            return JSONResponse(status_code=400, content={
                "success": False,
                "message": f"ไม่รู้จัก parser '{parser}' หรือยังไม่ได้ติดตั้ง (ที่มี: {', '.join(sorted(known)) or '-'})"})

    upload_dir = library.upload_dir()
    file_path = os.path.join(upload_dir, doc["filename"] or "")
    if not library.is_inside(upload_dir, file_path) or not os.path.isfile(file_path):
        return JSONResponse(status_code=404, content={"success": False, "message": "ไม่พบไฟล์ต้นฉบับบน Server"})

    removed = 0
    try:
        removed = parse_cache.clear(parse_cache.file_sha256(file_path))
    except OSError as e:
        print(f"[admin] could not hash {file_path} for the parse cache: {e}")

    ingestor = get_ingestor()
    await asyncio.to_thread(ingestor.creator.remove_document, doc_id)
    background_tasks.add_task(ingestor.process_document, doc_id, file_path, doc["book_title"],
                              doc["category"], parser, ocr)
    note = f" (ล้าง cache {removed} รายการ)" if removed else ""
    return {"success": True, "message": f"เริ่มอ่าน '{doc['filename']}' ใหม่แล้ว — ดูสถานะในตาราง{note}",
            "cache_entries_removed": removed, "parser": parser, "ocr": ocr}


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
