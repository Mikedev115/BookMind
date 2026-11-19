"""
RAG Creator — Builds FAISS index + BM25 corpus from source documents.
"""
import os
import pickle
import re
import threading
import unicodedata
from typing import List, Optional, Tuple

import faiss
import numpy as np
import config
from core.document_loader import DocumentLoader
from core.retrieval.index_meta import (
    ChunkDocs, IndexMismatchError, IndexPaths, atomic_write, build_meta, check_embedding_compat, read_docs, read_meta,
    write_meta, write_docs,
)
from core.retrieval.registry import create_embedder, create_keyword_retriever

# One writer at a time: several uploads may be ingested concurrently.
_WRITE_LOCK = threading.RLock()

# Extensions DocumentLoader understands; used when scanning a folder (the data dir also holds bookmind.db).
SUPPORTED_EXTENSIONS = (".jsonl", ".json", ".pdf", ".docx", ".doc", ".svg", ".xlsx", ".xls", ".csv",
                        ".pptx", ".html", ".htm", ".md", ".markdown", ".txt")

_SENTENCE_BREAK = re.compile(r"(?<=[.!?。！？…])\s+")
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s")
_THAI = re.compile("[\u0e00-\u0e7f]")
_THAI_LEADING_VOWELS = "เแโใไ"     # always belong to the syllable that FOLLOWS them


def _thai_words(text: str) -> Optional[List[str]]:
    """Dictionary word segmentation of a Thai run; None when pythainlp is unavailable."""
    try:
        from pythainlp.tokenize import word_tokenize
        return word_tokenize(text, engine="newmm", keep_whitespace=True)
    except Exception:
        return None


def _hard_slices(text: str, limit: int) -> List[str]:
    """Last resort for a run with no usable boundary: fixed-size slices that never split a character cluster
    (a combining vowel/tone mark stays with its base letter; a Thai leading vowel stays with its consonant)."""
    out, start = [], 0
    while len(text) - start > limit:
        cut = start + limit
        while cut > start + 1 and (unicodedata.category(text[cut])[0] == "M" or text[cut - 1] in _THAI_LEADING_VOWELS):
            cut -= 1
        out.append(text[start:cut])
        start = cut
    out.append(text[start:])
    return out


class TextChunker:
    """
    Splits text into overlapping chunks that start and end at natural boundaries.

    Text is first cut into units (a line; if too long, its sentences; if still too long, its
    space-separated clauses; if still too long, Thai dictionary words, and only as a last resort a
    cluster-safe slice). Units are then packed up to chunk_size characters. The overlap carried into
    the next chunk is made of whole trailing units, so no chunk begins mid-word. A markdown heading
    starts a new chunk once the current one is reasonably full (and carries no overlap).
    """
    def __init__(self, chunk_size=None, chunk_overlap=None):
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap

    @property
    def chunk_size(self):
        return self._chunk_size or config.CHUNK_SIZE

    @property
    def chunk_overlap(self):
        return self._chunk_overlap or config.CHUNK_OVERLAP

    # ── unit splitting ──────────────────────────
    def _words(self, run: str, limit: int) -> List[str]:
        """Pieces (each <= limit) of a run that has no spaces to break on."""
        words = _thai_words(run) if _THAI.search(run) else None
        if not words:
            return _hard_slices(run, limit)
        out = []
        for w in words:
            out.extend([w] if len(w) <= limit else _hard_slices(w, limit))
        return out

    def _split_line(self, line: str) -> List[Tuple[str, str]]:
        """[(joiner, text)] for one line; the joiner is what separated this unit from the previous one."""
        limit = self.chunk_size
        if len(line) <= limit:
            return [("", line)]
        units: List[Tuple[str, str]] = []
        for si, sentence in enumerate(_SENTENCE_BREAK.split(line)):
            sj = " " if si else ""
            if len(sentence) <= limit:
                units.append((sj, sentence))
                continue
            for ci, clause in enumerate(sentence.split()):
                cj = " " if ci else sj
                if len(clause) <= limit:
                    units.append((cj, clause))
                    continue
                for wi, word in enumerate(self._words(clause, limit)):
                    units.append((cj if wi == 0 else "", word))
        return units

    @staticmethod
    def _len(items: List[Tuple[str, str]]) -> int:
        return sum(len(t) for _, t in items) + sum(len(j) for j, _ in items[1:])

    @staticmethod
    def _render(items: List[Tuple[str, str]]) -> str:
        return "".join(((j if i else "") + t) for i, (j, t) in enumerate(items))

    def _tail(self, items: List[Tuple[str, str]], overlap: int) -> List[Tuple[str, str]]:
        """Whole trailing units of a finished chunk, at most `overlap` characters (never the entire chunk)."""
        if overlap <= 0:
            return []
        tail: List[Tuple[str, str]] = []
        for item in reversed(items):
            if self._len([item] + tail) > overlap:
                break
            tail = [item] + tail
        return tail[1:] if len(tail) == len(items) else tail

    # ── packing ─────────────────────────────────
    def chunk(self, text, metadata_prefix=""):
        if not text or not text.strip():
            return []
        limit, overlap = self.chunk_size, min(self.chunk_overlap, self.chunk_size // 2)

        units: List[Tuple[str, str, bool]] = []     # (joiner, text, starts_a_heading)
        for raw in text.splitlines():
            line = raw.strip()
            if not line:
                continue
            heading = bool(_HEADING.match(line))
            for k, (joiner, piece) in enumerate(self._split_line(line)):
                units.append(("\n" if k == 0 else joiner, piece, heading and k == 0))

        chunks: List[str] = []
        buf: List[Tuple[str, str]] = []
        size = 0

        def emit():
            body = self._render(buf)
            chunks.append(f"{metadata_prefix}\n{body}".strip() if metadata_prefix else body)

        for joiner, piece, heading in units:
            add = len(piece) + (len(joiner) if buf else 0)
            if buf and heading and size >= limit // 3:
                emit()                                # new section: start clean, no overlap
                buf, size, add = [], 0, len(piece)
            elif buf and size + add > limit:
                emit()
                buf = self._tail(buf, overlap)
                size = self._len(buf)
                add = len(piece) + (len(joiner) if buf else 0)
                while buf and size + add > limit:     # overlap too big for the next unit: shrink it
                    buf.pop(0)
                    size = self._len(buf)
                    add = len(piece) + (len(joiner) if buf else 0)
            buf.append((joiner, piece))
            size += add
        if buf:                                       # always holds at least one unit not yet emitted
            emit()
        return chunks


class RAGCreator:
    """
    Builds / extends the index. Embedder and keyword retriever come from the registry (config),
    the same slots the searcher uses, so documents and queries are always formatted consistently.
    Constructing a RAGCreator does not load any model.
    """
    def __init__(self, model_name=None, storage_dir=None, index_name=None):
        self._embedder = create_embedder(model_name)
        self.chunker = TextChunker()
        self.paths = IndexPaths(storage_dir or config.STORAGE_DIR, index_name or config.INDEX_NAME)

    @property
    def embedder(self):
        return self._embedder

    def process_single_file(self, filepath, book_title=None, category=None):
        """Processes a file using the DocumentLoader and returns chunk texts."""
        loaded_docs = DocumentLoader.load(filepath, book_title)
        all_chunks = []
        for doc in loaded_docs:
            prefix = doc["metadata_prefix"]
            if category and category not in prefix:
                prefix = f"[{category}] {prefix}".strip()
            all_chunks.extend(self.chunker.chunk(doc["content"], metadata_prefix=prefix))
        return all_chunks

    def create_embeddings(self, docs):
        """Embeddings (float32, normalised) for chunk texts, formatted for the configured model."""
        if not docs:
            return None
        return self._embedder.embed_documents(list(docs), batch_size=config.BATCH_SIZE, show_progress=True)

    # ── writing ─────────────────────────────────
    def _write_all(self, index, data, docs, keyword, created_at=None, embedding_meta=None):
        """embedding_meta: describe the vectors with the meta already on disk (remove_document keeps the
        old vectors, so the configured embedder must not overwrite what built them)."""
        p = self.paths
        os.makedirs(p.storage_dir, exist_ok=True)
        faiss.write_index(index, p.faiss + ".tmp")
        os.replace(p.faiss + ".tmp", p.faiss)
        atomic_write(p.data, lambda f: pickle.dump(data, f))
        atomic_write(p.keyword, lambda f: pickle.dump(keyword.export_state(), f))
        write_docs(p, docs)
        embedder_desc = {k: v for k, v in embedding_meta.items() if k != "dimension"} if embedding_meta \
            else self._embedder.describe()
        meta = build_meta(embedder_desc, index.d, keyword.describe(), len(data),
                          self.chunker.chunk_size, self.chunker.chunk_overlap, created_at)
        write_meta(p, meta)  # last: meta present == index complete

    def update_index(self, new_docs, doc_id=None, title=None, category=None):
        """
        Append chunks of ONE document to the index on disk (chunk ids stay stable).
        Raises IndexMismatchError if the existing index was built with another embedding setup.
        """
        if not new_docs:
            return False
        with _WRITE_LOCK:
            p = self.paths
            if not os.path.exists(p.faiss):
                return self.build_index([(list(new_docs), doc_id, title, category)])

            index = faiss.read_index(p.faiss)
            meta = read_meta(p)
            check_embedding_compat(meta, self._embedder.describe(), index.d)
            with open(p.data, "rb") as f:
                data = pickle.load(f)
            docs = read_docs(p)
            docs.pad_to(len(data))

            embs = self.create_embeddings(new_docs)
            if embs.shape[1] != index.d:
                raise IndexMismatchError(
                    f"มิติ embedding ไม่ตรงกับ index ({embs.shape[1]} vs {index.d}) — ต้อง rebuild index / "
                    f"embedding dimension differs from the index ({embs.shape[1]} vs {index.d}) — rebuild required.")
            index.add(embs)
            data = data + list(new_docs)
            docs.append(len(new_docs), doc_id, title, category)

            keyword = create_keyword_retriever()
            ok = False
            try:
                with open(p.keyword, "rb") as f:
                    ok = keyword.load_state(pickle.load(f))
            except (FileNotFoundError, EOFError, pickle.UnpicklingError, AttributeError, KeyError):
                ok = False
            if ok and len(keyword.export_state()["tokens"]) == len(data) - len(new_docs):
                keyword.add(list(new_docs))
            else:
                keyword.fit(data)
            self._write_all(index, data, docs, keyword, (meta or {}).get("created_at"))
            return True

    def remove_document(self, doc_id=None, titles=()):
        """
        Delete ONE document's chunks from the index on disk. Matches the doc id recorded at ingest; for
        indexes built without ids, falls back to the document title. Returns the number of chunks removed.
        Surviving chunks are renumbered (ids are only stable between changes), their vectors are copied,
        not re-embedded, and the index files are removed entirely when no chunk is left.
        """
        with _WRITE_LOCK:
            p = self.paths
            if not os.path.exists(p.faiss) or not os.path.exists(p.data):
                return 0
            with open(p.data, "rb") as f:
                data = pickle.load(f)
            docs = read_docs(p)
            docs.pad_to(len(data))
            removed = set(docs.remove(doc_id, titles))
            if not removed:
                return 0

            keep = [i for i in range(len(data)) if i not in removed]
            if not keep:
                for path in (p.faiss, p.data, p.keyword, p.docs, p.meta):
                    if os.path.exists(path):
                        os.remove(path)
                return len(removed)

            index = faiss.read_index(p.faiss)
            meta = read_meta(p) or {}
            new_data = [data[i] for i in keep]
            try:
                vectors = np.ascontiguousarray(index.reconstruct_n(0, index.ntotal)[keep], dtype="float32")
            except RuntimeError:        # an index type that cannot hand its vectors back: embed the survivors again
                vectors = self.create_embeddings(new_data)
            new_index = faiss.IndexFlatIP(vectors.shape[1])
            new_index.add(vectors)

            keyword = create_keyword_retriever()
            try:
                ok = False
                with open(p.keyword, "rb") as f:
                    ok = keyword.load_state(pickle.load(f))
                state = keyword.export_state() if ok else None
                if state and len(state["tokens"]) == len(data):
                    state["tokens"] = [t for i, t in enumerate(state["tokens"]) if i not in removed]
                    ok = keyword.load_state(state)
                else:
                    ok = False
            except (FileNotFoundError, EOFError, pickle.UnpicklingError, AttributeError, KeyError, TypeError):
                ok = False
            if not ok:
                keyword.fit(new_data)
            self._write_all(new_index, new_data, docs, keyword, meta.get("created_at"), meta.get("embedding"))
            return len(removed)

    def build_index(self, entries):
        """
        Full build. entries: iterable of (chunks, doc_id, title, category).
        Overwrites any existing index files for this index name.
        """
        data, docs = [], ChunkDocs()
        for chunks, doc_id, title, category in entries:
            if chunks:
                data.extend(chunks)
                docs.append(len(chunks), doc_id, title, category)
        if not data:
            return False
        with _WRITE_LOCK:
            embs = self.create_embeddings(data)
            index = faiss.IndexFlatIP(embs.shape[1])
            index.add(embs)
            keyword = create_keyword_retriever()
            keyword.fit(data)
            self._write_all(index, data, docs, keyword)
        return True

    def build_and_save(self, source_path=None, register=False):
        """
        Full build from every supported file under a directory (default: data/uploads).

        register=True also records each file in the documents table (re-using the row, title and category
        of a file that is already known) and stores its doc id in the index, so the library can list,
        retry and delete it. Chat attachments left in the folder by older versions (uuid file names) are
        never indexed.
        """
        from core import library
        source_path = source_path or library.upload_dir()
        db = None
        if register:
            from core.database import db
        entries, registered = [], []        # registered: (doc_id, n_chunks, error)
        for root, _dirs, files in os.walk(source_path):
            for filename in sorted(files):
                if not filename.lower().endswith(SUPPORTED_EXTENSIONS):
                    continue
                if library.is_temp_name(filename):
                    print(f"skip {filename}: looks like a chat attachment, not a library document")
                    continue
                filepath = os.path.join(root, filename)
                stem = os.path.splitext(filename)[0]
                doc_id, title, category = None, stem, None
                if db is not None:
                    rel = os.path.relpath(filepath, source_path)
                    row = db.find_document(rel)
                    if row:
                        doc_id, title, category = row["id"], row["book_title"] or stem, row["category"]
                    else:
                        doc_id = db.add_document(filename=rel, book_title=stem)
                try:
                    chunks = self.process_single_file(filepath, title if db is not None else None, category)
                    error = None if chunks else "ไม่สามารถแยกข้อมูลจากไฟล์ได้ หรือไฟล์ว่างเปล่า"
                except Exception as e:  # one bad file must not abort the whole build
                    print(f"skip {filename}: {e}")
                    chunks, error = [], str(e)
                if doc_id is not None:
                    registered.append((doc_id, len(chunks), error))
                entries.append((chunks, doc_id, title, category))
        ok = self.build_index(entries)
        if db is not None:
            for doc_id, n_chunks, error in registered:
                if ok and not error:
                    db.update_status(doc_id, "COMPLETED", total_chunks=n_chunks)
                else:
                    db.update_status(doc_id, "ERROR", error_message=error or "ไม่มีข้อความให้ทำดัชนี")
            if ok:      # a full build replaces the whole index: documents not in it are no longer searchable
                mine = {d for d, _, _ in registered}
                for row in db.get_all_documents():
                    if row["id"] not in mine and row["status"] in ("COMPLETED", "PROCESSING", "pending"):
                        db.update_status(row["id"], "ERROR", error_message="ไม่อยู่ในดัชนี (ไม่พบไฟล์ในโฟลเดอร์ที่ใช้สร้างดัชนี)")
        return ok
