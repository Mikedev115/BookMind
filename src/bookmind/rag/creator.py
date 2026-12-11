"""
RAG Creator — writes chunks into the library: Qdrant vectors, BM25 state and the chunk→document map.
"""
import hashlib
import logging
import os
import pickle
import re
import threading
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from bookmind import config
from bookmind.ingest.loader import DocumentLoader
from bookmind.ingest import parse as parse_file, to_markdown, to_plain_text
from bookmind.ingest.router import docling_handles
from bookmind.rag.index_meta import (
    ChunkDocs, IndexMismatchError, IndexPaths, atomic_write, build_meta, check_embedding_compat, read_docs, read_meta,
    write_meta, write_docs,
)
from bookmind.rag.registry import create_embedder, create_keyword_retriever
from bookmind.rag.stores.qdrant import QdrantStore

# One writer at a time: several uploads may be ingested concurrently.
_WRITE_LOCK = threading.RLock()

log = logging.getLogger(__name__)


def _one_line(value: Any) -> str:
    """A filename or a parser error can carry a newline; unescaped it forges a log record."""
    return str(value).replace("\r", " ").replace("\n", " ")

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

    # ── structure-aware chunking ────────────────
    @staticmethod
    def _split_table(text: str, limit: int) -> List[str]:
        """A table becomes whole chunks; rows are never cut in half."""
        lines = [line for line in text.splitlines() if line.strip()]
        if not lines:
            return []
        if len(text) <= limit:
            return [text]
        out, current, size = [], [], 0
        for line in lines:
            if current and size + len(line) + 1 > limit:
                out.append("\n".join(current))
                current, size = [], 0
            current.append(line)
            size += len(line) + 1
        if current:
            out.append("\n".join(current))
        return out

    def chunk_blocks(self, blocks, metadata_prefix=""):
        """Chunk a parsed document, keeping the section each chunk belongs to.

        Returns [(chunk_text, {"heading_path", "section_id", "page_from", "page_to"})].
        Packing follows chunk(): a heading starts a new chunk once the current one is a third
        full (and carries no overlap), overlap is whole trailing units, and a table is never
        split across chunks — a table alone makes its own chunk.
        """
        limit, overlap = self.chunk_size, min(self.chunk_overlap, self.chunk_size // 2)
        out: List[Tuple[str, Dict[str, Any]]] = []
        buf: List[Tuple[str, str]] = []
        size = 0
        pages: List[int] = []
        stack: List[Tuple[int, str]] = []       # [(level, text)] of the open sections
        section = 0
        chunk_section, chunk_path = 0, ""

        def path_now() -> str:
            return " > ".join(text for _level, text in stack)

        def emit(carry: bool = True):
            nonlocal buf, size, pages
            if not buf:
                return
            body = self._render(buf)
            text = f"{metadata_prefix}\n{body}".strip() if metadata_prefix else body
            out.append((text, {"heading_path": chunk_path, "section_id": chunk_section,
                               "page_from": min(pages) if pages else None,
                               "page_to": max(pages) if pages else None}))
            kept: List[Tuple[str, str]] = []
            if carry and overlap > 0:
                for item in reversed(buf):
                    if self._len([item] + kept) > overlap:
                        break
                    kept = [item] + kept
                if len(kept) == len(buf):
                    kept = kept[1:]             # never carry the whole chunk
            buf, size, pages = kept, self._len(kept), []

        def start():
            nonlocal chunk_section, chunk_path
            chunk_section, chunk_path = section, path_now()

        def add(joiner: str, piece: str, page):
            nonlocal size
            size += len(piece) + (len(joiner) if buf else 0)
            buf.append((joiner, piece))
            if page is not None:
                pages.append(int(page))

        for block in blocks:
            text = (block.text or "").strip("\n")
            if not text.strip():
                continue
            page = block.page

            if block.kind == "heading":
                level = max(1, min(6, int(block.level or 1)))
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, text.strip()))
                section += 1
                if buf and size >= limit // 3:
                    emit(carry=False)
                if not buf:
                    start()
                for k, (joiner, piece) in enumerate(self._split_line(text.strip())):
                    add("\n" if k == 0 else joiner, piece, page)
                continue

            if block.kind == "table":
                if buf:
                    emit(carry=False)
                for piece in self._split_table(text, limit):
                    start()
                    add("", piece, page)
                    emit(carry=False)
                continue

            first_line = True
            for line in text.splitlines():
                line = line.strip()
                if not line:
                    continue
                for k, (joiner, piece) in enumerate(self._split_line(line)):
                    j = "\n" if k == 0 else joiner     # every source line starts on a new line
                    if not buf:
                        start()
                    add_len = len(piece) + (len(j) if buf else 0)
                    if buf and size + add_len > limit:
                        emit(carry=True)
                        if not buf:
                            start()
                    add(j, piece, page)
                first_line = False

        emit(carry=False)
        return out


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
        # title -> how that document was read (parser/ocr/version); written into the index meta
        self.parse_provenance: Dict[str, Dict[str, Any]] = {}
        # set by process_single_file; consumed by update_index/build_index for the same file
        self.last_chunk_meta: List[Dict[str, Any]] = []
        self.last_toc: List[Dict[str, Any]] = []

    @property
    def embedder(self):
        return self._embedder

    def parse_document(self, filepath, book_title=None, parser=None, ocr=None):
        """Read one PDF through the parser slot and remember how it was read.

        The provenance lands in the index meta under the document title, so the admin page and
        a future re-parse can tell a docling-read book from a PyMuPDF one.
        """
        parsed = parse_file(filepath, parser=parser, ocr=ocr)
        key = self._prov_key(book_title or parsed.title or os.path.basename(filepath))
        self.parse_provenance[key] = {
            "parser": parsed.parser, "parser_version": parsed.parser_version, "ocr": parsed.ocr,
            "sha256": parsed.source.get("sha256", ""), "pages": parsed.pages, "chars": parsed.chars,
            "text_ratio": round(parsed.text_ratio, 3),
            "warnings": list(parsed.source.get("warnings") or []),
        }
        return parsed

    @staticmethod
    def _prov_key(title) -> str:
        return str(title or "")

    def _documents_meta(self, docs: ChunkDocs, existing: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Provenance of the documents that are in this index (drop rows of deleted documents)."""
        keys = {self._prov_key(d.get("title")) for d in docs.documents}
        merged = {k: v for k, v in (existing or {}).items() if k in keys}
        merged.update({k: v for k, v in self.parse_provenance.items() if k in keys})
        return merged

    def process_single_file(self, filepath, book_title=None, category=None, parser=None, ocr=None):
        """Chunk texts for one file. PDFs go through the parser slot (core/ingest), and so do the
        formats docling reads with structure (.docx/.pptx/.xlsx/.html/.epub); every other format
        keeps using DocumentLoader. Both end in the same TextChunker."""
        parsed = None
        if os.path.splitext(filepath)[1].lower() == ".pdf":
            parsed = self.parse_document(filepath, book_title, parser=parser, ocr=ocr)
        elif docling_handles(filepath):
            try:
                candidate = self.parse_document(filepath, book_title, parser="docling", ocr=ocr)
            except Exception as e:
                log.warning("docling could not read %s (%s); using DocumentLoader",
                            _one_line(os.path.basename(filepath)), _one_line(e))
                candidate = None
            if candidate is not None and candidate.blocks \
                    and "".join(b.text for b in candidate.blocks).strip():
                parsed = candidate
            elif candidate is not None:        # empty, but not an error: say it, then fall through
                log.warning("docling returned no text for %s; using DocumentLoader",
                            _one_line(os.path.basename(filepath)))
                key = self._prov_key(book_title or candidate.title or os.path.basename(filepath))
                self.parse_provenance.pop(key, None)      # provenance of a read we are not using

        if parsed is not None:
            if not parsed.blocks or not "".join(b.text for b in parsed.blocks).strip():
                self.last_chunk_meta, self.last_toc, self.last_content_hash = [], [], None
                return []
            # Fingerprint of the text the parser produced — the title prefix is added below, so two
            # copies of one file fingerprinted with different titles still match.
            self.last_content_hash = hashlib.sha256(
                "".join(b.text for b in parsed.blocks).encode("utf-8")).hexdigest()
            prefix = f"[{book_title}]" if book_title else ""
            if category and category not in prefix:
                prefix = f"[{category}] {prefix}".strip()
            pairs = self.chunker.chunk_blocks(parsed.blocks, metadata_prefix=prefix)
            self.last_chunk_meta = self._sections_from_toc([meta for _text, meta in pairs], parsed.toc)
            self.last_toc = self._resolve_toc(parsed, self.last_chunk_meta)
            key = self._prov_key(book_title or parsed.title or os.path.basename(filepath))
            if key in self.parse_provenance:
                self.parse_provenance[key]["toc"] = self.last_toc
            return [text for text, _meta in pairs]

        loaded_docs = DocumentLoader.load(filepath, book_title)
        self.last_content_hash = hashlib.sha256(
            "".join(doc["content"] for doc in loaded_docs).encode("utf-8")).hexdigest()
        all_chunks = []
        for doc in loaded_docs:
            prefix = doc["metadata_prefix"]
            if category and category not in prefix:
                prefix = f"[{category}] {prefix}".strip()
            all_chunks.extend(self.chunker.chunk(doc["content"], metadata_prefix=prefix))
        self.last_chunk_meta = [None] * len(all_chunks)
        self.last_toc = []
        return all_chunks

    @staticmethod
    def _edition_for(doc_id) -> Optional[Dict[str, Any]]:
        """Edition facts live in the documents table; a full rebuild must not lose them.
        When the row has no family yet, the family key is derived the same way ingest derives it."""
        if doc_id is None:
            return None
        from bookmind.platform import editions
        from bookmind.platform.db import db

        try:
            row = db.get_document(doc_id)
        except Exception:      # no ledger (a temp/storage-only build) must not fail the index build
            return None
        if not row:
            return None
        name = row.get("book_title") or row.get("filename") or ""
        return {"year": row.get("edition_year"),
                "edition_status": row.get("edition_status") or "unknown",
                "family": row.get("family") or editions.family_key(name),
                "valid_to": row.get("valid_to")}

    @staticmethod
    def _sections_from_toc(chunk_meta: List[Dict[str, Any]], toc) -> List[Dict[str, Any]]:
        """Give sections to a text-only PDF: PyMuPDF hands back bookmarks with page numbers, not
        heading blocks, so a chunk belongs to the last bookmark whose page it starts on or after.

        Does nothing when the parser already produced heading blocks (docling/markdown).
        """
        if not chunk_meta or any((meta or {}).get("section_id") for meta in chunk_meta):
            return chunk_meta
        entries = [entry for entry in (toc or []) if entry.get("page")]
        if not entries:
            return chunk_meta
        boundaries = [(int(entry["page"]), index, str(entry.get("title") or "").strip())
                      for index, entry in enumerate(sorted(entries, key=lambda e: int(e["page"])), start=1)]
        for meta in chunk_meta:
            page = (meta or {}).get("page_from")
            if page is None:
                continue
            current = None
            for start_page, section, title in boundaries:
                if int(page) >= start_page:
                    current = (section, title)
                else:
                    break
            if current:
                meta["section_id"], meta["heading_path"] = current
        return chunk_meta

    @staticmethod
    def _resolve_toc(parsed, chunk_meta: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Attach a section id to each outline entry, so an agent can jump from the table of
        contents straight to the chunks of that section.

        A heading block names its section directly; a PDF bookmark (PyMuPDF) only has a page, so
        it takes the section of the first chunk starting on or after that page.
        """
        by_heading: Dict[str, int] = {}
        by_page: Dict[int, int] = {}
        for meta in chunk_meta or []:
            if not meta:
                continue
            path = str(meta.get("heading_path") or "").strip()
            if path:
                by_heading.setdefault(path.split(" > ")[-1].strip(), meta.get("section_id"))
            page = meta.get("page_from")
            if page is not None:
                by_page.setdefault(int(page), meta.get("section_id"))
        pages_sorted = sorted(by_page)

        out: List[Dict[str, Any]] = []
        for entry in (parsed.toc or [])[:300]:
            title = str(entry.get("title") or "").strip()
            if not title:
                continue
            section = by_heading.get(title)
            if section is None and entry.get("page"):
                for page in pages_sorted:
                    if page >= int(entry["page"]):
                        section = by_page[page]
                        break
            out.append({"level": int(entry.get("level") or 0), "title": title,
                        "page": entry.get("page"), "section": section})
        return out

    def create_embeddings(self, docs):
        """Embeddings (float32, normalised) for chunk texts, formatted for the configured model."""
        if not docs:
            return None
        return self._embedder.embed_documents(list(docs), batch_size=config.BATCH_SIZE, show_progress=True)

    # ── writing ─────────────────────────────────
    def _payloads(self, data, docs, start: int = 0, end: int = None) -> List[Dict[str, Any]]:
        """What a point carries besides its vector: the text, and enough document context
        that an external agent can cite a passage without opening any sidecar file."""
        end = len(data) if end is None else end
        positions = docs.chunk_positions()
        out: List[Dict[str, Any]] = []
        for chunk_id in range(start, end):
            info = docs.info(chunk_id)
            pages = docs.page_range(chunk_id) or [None, None]
            out.append({
                "text": data[chunk_id],
                "doc_id": info.get("doc_id"),
                "title": info.get("title") or "",
                "category": info.get("category"),
                "year": info.get("year"),
                "edition_status": info.get("edition_status") or "unknown",
                "family": info.get("family"),
                "valid_to": info.get("valid_to"),
                "heading": docs.heading(chunk_id),
                "section": docs.section(chunk_id),
                "page_from": pages[0],
                "page_to": pages[1],
                "chunk_index": positions[chunk_id] if chunk_id < len(positions) else chunk_id,
            })
        return out

    def _write_sidecars(self, data, docs, keyword, dimension: int, created_at=None,
                        embedding_meta=None, documents_meta=None, collection: str = None):
        """Keyword state, the chunk→document map and the meta file — written last, because the
        meta file is what tells every reader the index is complete."""
        p = self.paths
        os.makedirs(p.storage_dir, exist_ok=True)
        atomic_write(p.keyword, lambda f: pickle.dump(keyword.export_state(), f))
        write_docs(p, docs)
        embedder_desc = {k: v for k, v in embedding_meta.items() if k != "dimension"} if embedding_meta \
            else self._embedder.describe()
        meta = build_meta(embedder_desc, dimension, keyword.describe(), len(data),
                          self.chunker.chunk_size, self.chunker.chunk_overlap, created_at)
        if documents_meta:
            meta["documents"] = documents_meta
        meta["store"] = {"kind": "qdrant", "collection": collection}
        write_meta(p, meta)

    def _write_all(self, vectors, data, docs, keyword, created_at=None, embedding_meta=None,
                   documents_meta=None):
        """Replace the whole collection. embedding_meta: describe the vectors with the meta already on
        disk (remove_document keeps the old vectors, so the configured embedder must not overwrite
        what built them)."""
        p = self.paths
        os.makedirs(p.storage_dir, exist_ok=True)
        store = QdrantStore(p)
        embedder_desc = {k: v for k, v in embedding_meta.items() if k != "dimension"} if embedding_meta \
            else self._embedder.describe()
        collection = store.recreate(vectors, self._payloads(data, docs), p.index_name,
                                    embedder_desc.get("model") or "embedder")
        self._write_sidecars(data, docs, keyword, int(vectors.shape[1]), created_at, embedding_meta,
                             documents_meta, collection)

    def update_index(self, new_docs, doc_id=None, title=None, category=None, chunk_meta=None, edition=None):
        """
        Append chunks of ONE document to the index on disk (chunk ids stay stable).
        Raises IndexMismatchError if the existing index was built with another embedding setup.
        """
        if not new_docs:
            return False
        with _WRITE_LOCK:
            p = self.paths
            if not os.path.exists(p.store):
                return self.build_index([(list(new_docs), doc_id, title, category,
                                           list(chunk_meta if chunk_meta is not None else self.last_chunk_meta))])

            store = QdrantStore(p)
            store.open()
            meta = read_meta(p)
            check_embedding_compat(meta, self._embedder.describe(), store.dimension)
            data = store.texts()
            docs = read_docs(p)
            docs.pad_to(len(data))

            embs = np.ascontiguousarray(self.create_embeddings(new_docs), dtype="float32")
            if int(embs.shape[1]) != store.dimension:
                raise IndexMismatchError(
                    f"มิติ embedding ไม่ตรงกับ index ({embs.shape[1]} vs {store.dimension}) — ต้อง rebuild index / "
                    f"embedding dimension differs from the index ({embs.shape[1]} vs {store.dimension}) — rebuild required.")
            start = len(data)
            meta_rows = list(chunk_meta if chunk_meta is not None else self.last_chunk_meta)[:len(new_docs)]
            docs.append(len(new_docs), doc_id, title, category,
                        headings=[(m or {}).get("heading_path") for m in meta_rows],
                        sections=[(m or {}).get("section_id") for m in meta_rows],
                        pages=[[(m or {}).get("page_from"), (m or {}).get("page_to")] if m else None
                               for m in meta_rows],
                        edition=edition or self._edition_for(doc_id))
            data = data + list(new_docs)
            store.append(embs, self._payloads(data, docs, start=start), start=start)

            keyword = create_keyword_retriever()
            ok = False
            try:
                with open(p.keyword, "rb") as f:
                    ok = keyword.load_state(pickle.load(f))
            except (FileNotFoundError, EOFError, pickle.UnpicklingError, AttributeError, KeyError):
                ok = False
            if ok and len(keyword.export_state()["tokens"]) == start:
                keyword.add(list(new_docs))
            else:
                keyword.fit(data)
            self._write_sidecars(data, docs, keyword, store.dimension, (meta or {}).get("created_at"),
                                 documents_meta=self._documents_meta(docs, (meta or {}).get("documents")),
                                 collection=store.collection)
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
            if not os.path.exists(p.store):
                return 0
            store = QdrantStore(p)
            try:
                data = store.texts()
            except FileNotFoundError:
                return 0
            docs = read_docs(p)
            docs.pad_to(len(data))
            removed = set(docs.remove(doc_id, titles))
            if not removed:
                return 0

            keep = [i for i in range(len(data)) if i not in removed]
            if not keep:
                store.drop()
                for path in (p.keyword, p.docs, p.meta):
                    if os.path.exists(path):
                        os.remove(path)
                return len(removed)

            meta = read_meta(p) or {}
            new_data = [data[i] for i in keep]
            _ids, stored = store.all_vectors()
            if len(stored) != len(data):        # collection and sidecar disagree: embed the survivors again
                vectors = self.create_embeddings(new_data)
            else:
                vectors = np.ascontiguousarray(stored[keep], dtype="float32")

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
            self._write_all(vectors, new_data, docs, keyword, meta.get("created_at"), meta.get("embedding"),
                            documents_meta=self._documents_meta(docs, meta.get("documents")))
            return len(removed)

    def build_index(self, entries):
        """
        Full build. entries: iterable of (chunks, doc_id, title, category).
        Overwrites any existing index files for this index name.
        """
        data, docs = [], ChunkDocs()
        for entry in entries:
            chunks, doc_id, title, category = entry[:4]
            chunk_meta = entry[4] if len(entry) > 4 else None
            edition = entry[5] if len(entry) > 5 else self._edition_for(doc_id)
            if chunks:
                data.extend(chunks)
                meta_rows = list(chunk_meta or [])[:len(chunks)]
                docs.append(len(chunks), doc_id, title, category,
                            headings=[(m or {}).get("heading_path") for m in meta_rows],
                            sections=[(m or {}).get("section_id") for m in meta_rows],
                            pages=[[(m or {}).get("page_from"), (m or {}).get("page_to")] if m else None
                                   for m in meta_rows],
                            edition=edition)
        if not data:
            return False
        with _WRITE_LOCK:
            embs = np.ascontiguousarray(self.create_embeddings(data), dtype="float32")
            keyword = create_keyword_retriever()
            keyword.fit(data)
            self._write_all(embs, data, docs, keyword, documents_meta=self._documents_meta(docs))
        return True

    def build_and_save(self, source_path=None, register=False):
        """
        Full build from every supported file under a directory (default: data/uploads).

        register=True also records each file in the documents table (re-using the row, title and category
        of a file that is already known) and stores its doc id in the index, so the library can list,
        retry and delete it. Chat attachments left in the folder by older versions (uuid file names) are
        never indexed.
        """
        from bookmind.platform import library
        source_path = source_path or library.upload_dir()
        self.parse_provenance.clear()          # a full build replaces the whole index
        db = None
        if register:
            from bookmind.platform.db import db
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
                entries.append((chunks, doc_id, title, category, list(self.last_chunk_meta)))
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
