"""
RAGSearcher: the single facade over the RAG layer (retrieval only; no LLM involved).

    searcher = RAGSearcher()
    searcher.load_index()                    # FileNotFoundError: no index built yet
                                             # IndexMismatchError: built with another embedding setup
    searcher.search(query, top_k)            -> [(text, score)]
    searcher.search_detailed(query, top_k)   -> [{"id", "text", "score", "title", "category", "doc_id"}]
    searcher.get_chunk(id)                   -> dict | None
    searcher.neighbors(id, before=1, after=1)-> [dict]  (same document, in order)
    searcher.list_documents()                -> [{"title", "category", "chunks", "first_id", "doc_id"}]
    searcher.reload_index()                  -> bool (hot reload; picks up changed Settings too)

Models load lazily on first search; importing/constructing never loads weights.
"""
from core.retrieval.index_meta import IndexMismatchError  # noqa: F401  (re-exported for callers)
from core.retrieval.pipeline import RetrievalPipeline


class RAGSearcher:
    def __init__(self, model_embedding=None, model_reranking=None):
        # Optional per-instance overrides; by default models come from config (DB > env > default).
        self.pipeline = RetrievalPipeline(embedding_model=model_embedding, reranker_model=model_reranking)

    @property
    def data(self):
        return self.pipeline.data

    def load_index(self, storage_dir=None, index_name=None):
        self.pipeline.load_index(storage_dir, index_name)

    def reload_index(self):
        return self.pipeline.reload_index()

    def search(self, query, top_k=None, context_budget=None):
        return self.pipeline.search(query, top_k, context_budget=context_budget)

    def search_detailed(self, query, top_k=None):
        return self.pipeline.search_detailed(query, top_k)

    def get_chunk(self, chunk_id):
        return self.pipeline.get_chunk(chunk_id)

    def neighbors(self, chunk_id, before=1, after=1):
        return self.pipeline.neighbors(chunk_id, before, after)

    def list_documents(self):
        return self.pipeline.list_documents()
