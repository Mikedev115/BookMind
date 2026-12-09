import sqlite3
import os
import json
from datetime import datetime
from bookmind import config

DB_PATH = os.path.join(config.DATA_DIR, "bookmind.db")

class Database:
    def __init__(self):
        self.init_db()

    def get_connection(self):
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        return conn

    def init_db(self):
        os.makedirs(config.DATA_DIR, exist_ok=True)
        with self.get_connection() as conn:
            # Table for Chat Sessions
            conn.execute("""
                CREATE TABLE IF NOT EXISTS chats (
                    id TEXT PRIMARY KEY,
                    title TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            # Table for Messages
            conn.execute("""
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id TEXT,
                    role TEXT,
                    content TEXT,
                    metadata TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (chat_id) REFERENCES chats (id) ON DELETE CASCADE
                )
            """)
            # Table for Settings
            conn.execute("""
                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value TEXT
                )
            """)
            
            # Table for Documents (Ingestion Tracking)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    filename TEXT,
                    book_title TEXT,
                    category TEXT,
                    status TEXT DEFAULT 'pending',
                    total_chunks INTEGER DEFAULT 0,
                    error_message TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
    
            # parse provenance, added after the table existed: SQLite has no ADD COLUMN IF NOT EXISTS
            columns = {row["name"] for row in conn.execute("PRAGMA table_info(documents)")}
            for column in ("parser", "parser_version", "ocr", "parsed_at"):
                if column not in columns:
                    conn.execute(f"ALTER TABLE documents ADD COLUMN {column} TEXT")
    
            # Edition columns (v6.1). `status` above is the ingestion state (pending/COMPLETED/FAILED);
            # the edition state has its own column, or the two meanings would overwrite each other.
            # An existing library gets edition_status='unknown' and stays searchable exactly as before.
            for column, sql_type in (("family", "TEXT"), ("edition_year", "INTEGER"),
                                     ("valid_from", "TEXT"), ("valid_to", "TEXT"),
                                     ("edition_status", "TEXT DEFAULT 'unknown'"),
                                     ("content_hash", "TEXT"), ("supersedes", "INTEGER")):
                if column not in columns:
                    conn.execute(f"ALTER TABLE documents ADD COLUMN {column} {sql_type}")
            
            # ── [LLM providers] table (owned by core/llm/registry.py) ──
            conn.execute("""
                CREATE TABLE IF NOT EXISTS providers (
                    id TEXT PRIMARY KEY,
                    name TEXT,
                    base_url TEXT,
                    api_format TEXT,
                    api_keys TEXT,
                    models TEXT,
                    manual_models TEXT,
                    models_fetched_at REAL,
                    enabled INTEGER DEFAULT 1,
                    builtin INTEGER DEFAULT 0,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)

            conn.commit()

    def create_chat(self, chat_id, title="New Chat"):
        with self.get_connection() as conn:
            conn.execute("INSERT INTO chats (id, title) VALUES (?, ?)", (chat_id, title))
            conn.commit()

    def delete_chat(self, chat_id):
        with self.get_connection() as conn:
            conn.execute("DELETE FROM chats WHERE id = ?", (chat_id,))
            conn.commit()

    def add_message(self, chat_id, role, content, metadata=None):
        meta_json = json.dumps(metadata) if metadata else None
        with self.get_connection() as conn:
            conn.execute(
                "INSERT INTO messages (chat_id, role, content, metadata) VALUES (?, ?, ?, ?)",
                (chat_id, role, content, meta_json)
            )
            # Update chat's updated_at
            conn.execute("UPDATE chats SET updated_at = CURRENT_TIMESTAMP WHERE id = ?", (chat_id,))
            conn.commit()

    def get_chats(self):
        with self.get_connection() as conn:
            cursor = conn.execute("SELECT * FROM chats ORDER BY updated_at DESC")
            return [dict(row) for row in cursor.fetchall()]

    def get_messages(self, chat_id):
        with self.get_connection() as conn:
            cursor = conn.execute("SELECT * FROM messages WHERE chat_id = ? ORDER BY created_at ASC", (chat_id,))
            return [dict(row) for row in cursor.fetchall()]

    # ── Document Management ────────────────────────────────────
    def add_document(self, filename, book_title=None, category=None, family=None, edition_year=None,
                     valid_from=None, valid_to=None, edition_status="unknown", content_hash=None,
                     supersedes=None):
        with self.get_connection() as conn:
            cursor = conn.execute(
                "INSERT INTO documents (filename, book_title, category, family, edition_year, valid_from,"
                " valid_to, edition_status, content_hash, supersedes) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (filename, book_title, category, family, edition_year, valid_from, valid_to,
                 edition_status or "unknown", content_hash, supersedes)
            )
            conn.commit()
            return cursor.lastrowid

    def update_edition(self, doc_id, **fields):
        """Set edition fields by name: family, edition_year, valid_from/valid_to, edition_status,
        content_hash, supersedes. Only the columns someone passes are written."""
        allowed = {"family", "edition_year", "valid_from", "valid_to", "edition_status",
                   "content_hash", "supersedes"}
        names = [k for k in fields if k in allowed]
        if not names:
            return
        with self.get_connection() as conn:
            conn.execute(
                f"UPDATE documents SET {', '.join(f'{n} = ?' for n in names)} WHERE id = ?",
                [fields[n] for n in names] + [doc_id],
            )
            conn.commit()

    def find_document_by_hash(self, content_hash):
        """The oldest row whose parsed text is byte-identical, or None (duplicate detection)."""
        if not content_hash:
            return None
        with self.get_connection() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE content_hash = ? AND status = 'COMPLETED' ORDER BY id ASC LIMIT 1",
                (content_hash,),
            ).fetchone()
            return dict(row) if row else None

    def documents_in_family(self, family):
        """Every row of one edition family, newest year first (a NULL year counts as unknown)."""
        if not family:
            return []
        with self.get_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM documents WHERE family = ? ORDER BY edition_year IS NULL, edition_year DESC, id DESC",
                (family,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_document(self, doc_id):
        with self.get_connection() as conn:
            cursor = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,))
            row = cursor.fetchone()
            return dict(row) if row else None

    def find_document(self, filename):
        """The document row registered under this file name (the newest one), or None."""
        with self.get_connection() as conn:
            cursor = conn.execute("SELECT * FROM documents WHERE filename = ? ORDER BY id DESC LIMIT 1", (filename,))
            row = cursor.fetchone()
            return dict(row) if row else None

    def count_documents_with_file(self, filename):
        with self.get_connection() as conn:
            return conn.execute("SELECT COUNT(*) FROM documents WHERE filename = ?", (filename,)).fetchone()[0]

    def get_all_documents(self):
        with self.get_connection() as conn:
            cursor = conn.execute("SELECT * FROM documents ORDER BY created_at DESC")
            return [dict(row) for row in cursor.fetchall()]

    def update_status(self, doc_id, status, error_message=None, total_chunks=None):
        with self.get_connection() as conn:
            if total_chunks is not None:
                conn.execute(
                    "UPDATE documents SET status = ?, error_message = ?, total_chunks = ? WHERE id = ?",
                    (status, error_message, total_chunks, doc_id)
                )
            else:
                conn.execute(
                    "UPDATE documents SET status = ?, error_message = ? WHERE id = ?",
                    (status, error_message, doc_id)
                )
            conn.commit()

    def update_parse_info(self, doc_id, parser=None, ocr=None, parser_version=None, parsed_at=None):
        with self.get_connection() as conn:
            conn.execute(
                "UPDATE documents SET parser = ?, parser_version = ?, ocr = ?, parsed_at = ? WHERE id = ?",
                (parser, parser_version, ocr, parsed_at or datetime.now().isoformat(timespec="seconds"), doc_id),
            )

    def delete_document(self, doc_id):
        with self.get_connection() as conn:
            conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
            conn.commit()

    # ── [LLM providers] CRUD (used only by core/llm/registry.py) ──
    # api_keys is stored as written (comma-separated); registry never returns it through any API.
    _PROVIDER_COLS = ("name", "base_url", "api_format", "api_keys", "models",
                      "manual_models", "models_fetched_at", "enabled", "builtin")

    def list_provider_rows(self):
        with self.get_connection() as conn:
            cursor = conn.execute("SELECT * FROM providers ORDER BY builtin DESC, created_at ASC, id ASC")
            return [dict(row) for row in cursor.fetchall()]

    def get_provider_row(self, provider_id):
        with self.get_connection() as conn:
            row = conn.execute("SELECT * FROM providers WHERE id = ?", (provider_id,)).fetchone()
            return dict(row) if row else None

    def insert_provider_row(self, provider_id, ignore_existing=False, **fields):
        cols = [c for c in self._PROVIDER_COLS if c in fields]
        sql = "INSERT OR IGNORE" if ignore_existing else "INSERT"
        with self.get_connection() as conn:
            conn.execute(
                f"{sql} INTO providers (id{''.join(', ' + c for c in cols)}) VALUES (?{', ?' * len(cols)})",
                [provider_id] + [fields[c] for c in cols],
            )
            conn.commit()

    def update_provider_row(self, provider_id, **fields):
        cols = [c for c in self._PROVIDER_COLS if c in fields]
        if not cols:
            return
        with self.get_connection() as conn:
            conn.execute(
                f"UPDATE providers SET {', '.join(c + ' = ?' for c in cols)} WHERE id = ?",
                [fields[c] for c in cols] + [provider_id],
            )
            conn.commit()

    def delete_provider_row(self, provider_id):
        with self.get_connection() as conn:
            conn.execute("DELETE FROM providers WHERE id = ?", (provider_id,))
            conn.commit()

    # ── Settings ───────────────────────────────────────────────
    def set_setting(self, key, value):
        with self.get_connection() as conn:
            conn.execute("INSERT OR REPLACE INTO settings (key, value) VALUES (?, ?)", (key, value))
            conn.commit()

    def get_setting(self, key, default=None):
        with self.get_connection() as conn:
            cursor = conn.execute("SELECT value FROM settings WHERE key = ?", (key,))
            row = cursor.fetchone()
            return row["value"] if row else default

    def get_all_settings(self):
        with self.get_connection() as conn:
            cursor = conn.execute("SELECT * FROM settings")
            return {row["key"]: row["value"] for row in cursor.fetchall()}

db = Database()
