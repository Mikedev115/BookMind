import os
import asyncio
from typing import Callable, Optional

from core import library
from core.database import db
from rag_creator import RAGCreator


class Ingestor:
    """
    Adds documents to / removes them from the library. The three stores it keeps in step are the index
    on disk, the source file in data/uploads and the documents table.

    reload_index: called after the index on disk changed so a running searcher picks it up
    (services.chat_service.ChatService.reload_searcher). It is NOT needed to exist at construction time:
    the first upload on a fresh install happens before any index does.
    """
    def __init__(self, reload_index: Optional[Callable[[], object]] = None):
        self._creator = None
        self._reload_index = reload_index

    @property
    def creator(self):
        # Created on the first real upload, not at import (RAGCreator itself loads no model either)
        if self._creator is None:
            self._creator = RAGCreator()
        return self._creator

    async def _reload(self):
        fn = self._reload_index
        if fn:
            await asyncio.to_thread(fn)

    async def process_document(self, doc_id, filepath, book_title=None, category=None,
                               parser=None, ocr=None):
        """
        Background task to process a document and update the index.

        parser/ocr override the configured reader for THIS document only (used by re-parse);
        what actually read the file is stored on the documents row afterwards.
        """
        try:
            db.update_status(doc_id, "PROCESSING")
            print(f"[ingest] start document {doc_id} ({filepath})")

            # Blocking CPU/GPU work runs in a thread so the event loop stays free
            chunks = await asyncio.to_thread(self.creator.process_single_file, filepath, book_title,
                                             category, parser, ocr)
            if not chunks:
                raise ValueError("ไม่สามารถแยกข้อมูลจากไฟล์ได้ หรือไฟล์ว่างเปล่า")

            title = book_title or os.path.splitext(os.path.basename(filepath))[0]
            success = await asyncio.to_thread(
                self.creator.update_index, chunks, doc_id=doc_id, title=title, category=category
            )
            if not success:
                raise RuntimeError("ไม่สามารถอัปเดต Index ได้")

            if db.get_document(doc_id) is None:
                # deleted while it was still being processed: do not leave its chunks behind
                await asyncio.to_thread(self.creator.remove_document, doc_id, (title,))
                print(f"[ingest] document {doc_id} was deleted during processing; chunks removed")
            else:
                db.update_status(doc_id, "COMPLETED", total_chunks=len(chunks))
                info = (self.creator.parse_provenance or {}).get(str(title)) or {}
                if info:
                    db.update_parse_info(doc_id, info.get("parser"), info.get("ocr"),
                                         info.get("parser_version"))
                print(f"[ingest] document {doc_id} done ({len(chunks)} chunks)")

            await self._reload()

        except Exception as e:
            error_msg = str(e)
            print(f"[ingest] document {doc_id} failed: {error_msg}")
            db.update_status(doc_id, "ERROR", error_message=error_msg)

    async def delete_document(self, doc_id) -> Optional[dict]:
        """
        Remove a document everywhere: its chunks from the index (so it can no longer be searched or cited),
        its source file in data/uploads (so a rebuild does not bring it back) and its row.
        Returns {"chunks_removed", "file_removed"}, or None if there is no such document.
        """
        doc = db.get_document(doc_id)
        if doc is None:
            return None
        titles = [t for t in (doc.get("book_title"), os.path.splitext(doc.get("filename") or "")[0]) if t]
        removed = await asyncio.to_thread(self.creator.remove_document, doc_id, titles)

        file_removed = False
        name = doc.get("filename") or ""
        path = os.path.join(library.upload_dir(), name)
        # keep the file while another row still points at it (the same file name uploaded twice)
        if name and library.is_inside(library.upload_dir(), path) and os.path.isfile(path) \
                and db.count_documents_with_file(name) <= 1:
            try:
                os.remove(path)
                file_removed = True
            except OSError as e:
                print(f"[ingest] could not remove {path}: {e}")

        db.delete_document(doc_id)
        if removed:
            await self._reload()
        return {"chunks_removed": removed, "file_removed": file_removed}
