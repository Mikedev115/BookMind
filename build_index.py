"""
Entry point: build or rebuild the index from source files.

Usage:
    python3 build_index.py                  # build only if no index exists (source: data/uploads)
    python3 build_index.py --force          # delete the old index files and rebuild
    python3 build_index.py --source DIR     # read files from another folder

Models and keyword settings come from config/DB (embedding_model, keyword_tokenizer, ...).
Every file is also registered in the documents table (an already known file keeps its row, title and
category), so the library lists it and it can be retried or deleted from the web app. Chat attachments
are not part of the library and are skipped.
"""
import argparse
import os

import config
from core.retrieval.index_meta import IndexPaths


def main():
    parser = argparse.ArgumentParser(description="Build the RAG index from source data")
    parser.add_argument("--force", action="store_true", help="Rebuild even if an index exists")
    parser.add_argument("--source", default=os.path.join(config.DATA_DIR, "uploads"), help="Folder with documents")
    args = parser.parse_args()

    paths = IndexPaths(config.STORAGE_DIR, config.INDEX_NAME)
    if os.path.exists(paths.faiss) and not args.force:
        print(f"Index already exists: {paths.faiss}\nUse --force to rebuild.")
        return

    if args.force:
        for f in (paths.faiss, paths.data, paths.keyword, paths.docs, paths.meta):
            if os.path.exists(f):
                os.remove(f)

    from rag_creator import RAGCreator   # imported late: nothing heavy loads before the build starts
    print(f"Embedding model: {config.MODEL_EMBEDDING}\nKeyword: {config.KEYWORD_RETRIEVER} "
          f"({config.KEYWORD_TOKENIZER})\nSource: {args.source}")
    ok = RAGCreator().build_and_save(source_path=args.source, register=True)
    print("Index built." if ok else "Nothing to index (no supported files / no text).")


if __name__ == "__main__":
    main()
