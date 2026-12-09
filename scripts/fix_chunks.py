"""
Recompute each document's total_chunks in the DB from the index's chunk->document map
(storage/<name>_docs.json). Only documents indexed with a DB id (web upload / rebuild_all.py) match.
"""
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bookmind.platform.db import db
from bookmind.rag.index_meta import IndexPaths, read_docs
from bookmind import config


def fix_chunk_counts():
    paths = IndexPaths(config.STORAGE_DIR, config.INDEX_NAME)
    docs = read_docs(paths)
    if not len(docs):
        print(f"No chunk->document map at {paths.docs}")
        return
    counts = {}
    for entry in docs.list_documents():
        if entry["doc_id"] is not None:
            counts[entry["doc_id"]] = counts.get(entry["doc_id"], 0) + entry["chunks"]
    print(f"Chunks in index: {len(docs)}; documents with DB id: {len(counts)}")
    for doc in db.get_all_documents():
        n = counts.get(doc["id"], 0)
        if n:
            db.update_status(doc["id"], "completed", total_chunks=n)
            print(f"Updated {doc['filename']}: {n} chunks")
        else:
            print(f"No chunks found for {doc['filename']} (id {doc['id']})")


if __name__ == "__main__":
    fix_chunk_counts()
