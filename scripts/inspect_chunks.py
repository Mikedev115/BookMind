"""Print the first chunks of the index and its meta (what built it)."""
import json
import os
import pickle
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from core.retrieval.index_meta import IndexPaths, read_docs, read_meta


def inspect():
    paths = IndexPaths(config.STORAGE_DIR, config.INDEX_NAME)
    if not os.path.exists(paths.data):
        print("No index.")
        return
    print("meta:", json.dumps(read_meta(paths), ensure_ascii=False, indent=2))
    with open(paths.data, "rb") as f:
        chunks = pickle.load(f)
    docs = read_docs(paths)
    print(f"{len(chunks)} chunks, {len(docs.list_documents())} documents")
    for i in range(min(5, len(chunks))):
        print(f"--- Chunk {i} ({docs.info(i).get('title')}) ---")
        print(chunks[i][:200])


if __name__ == "__main__":
    inspect()
