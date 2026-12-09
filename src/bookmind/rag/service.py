"""
RAGSearcher: the single facade over the RAG layer (retrieval only; no LLM involved).

    searcher = RAGSearcher()
    searcher.load_index()                    # FileNotFoundError: no index built yet
                                             # IndexMismatchError: built with another embedding setup
    searcher.search(query, top_k)            -> [(text, score)]
    searcher.search_detailed(query, top_k)   -> [{"id", "text", "score", "title", "category", "doc_id",
                                                 "heading", "section", "page_from", "page_to"}]
                                             # titles=/categories=/doc_ids= narrow the search
    searcher.get_chunk(id)                   -> dict | None
    searcher.neighbors(id, before=1, after=1)-> [dict]  (same document, in order)
    searcher.list_documents()                -> [{"title", "category", "chunks", "first_id", "doc_id"}]
    searcher.resolve_document(doc_id, title) -> dict | None
    searcher.outline(doc_id, title)          -> [{"level", "title", "page", "section"}]
    searcher.section_chunks(title, section_id, offset, limit) -> [dict]
    searcher.reload_index()                  -> bool (hot reload; picks up changed Settings too)

Models load lazily on first search; importing/constructing never loads weights.
"""
from bookmind.rag.index_meta import IndexMismatchError  # noqa: F401  (re-exported for callers)
from bookmind.rag.pipeline import RetrievalPipeline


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

    def search(self, query, top_k=None, context_budget=None, **filters):
        return self.pipeline.search(query, top_k, context_budget=context_budget, **filters)

    def search_detailed(self, query, top_k=None, titles=None, categories=None, doc_ids=None,
                        family=None, year=None, include_superseded=False, include_expired=False):
        return self.pipeline.search_detailed(query, top_k, doc_ids=doc_ids, titles=titles,
                                             categories=categories, family=family, year=year,
                                             include_superseded=include_superseded,
                                             include_expired=include_expired)

    def resolve_document(self, doc_id=None, title=None):
        return self.pipeline.resolve_document(doc_id=doc_id, title=title)

    def outline(self, doc_id=None, title=None):
        return self.pipeline.outline(doc_id=doc_id, title=title)

    def section_chunks(self, doc_id=None, title=None, section_id=None, offset=0, limit=6):
        return self.pipeline.section_chunks(doc_id=doc_id, title=title, section_id=section_id,
                                            offset=offset, limit=limit)

    def get_chunk(self, chunk_id):
        return self.pipeline.get_chunk(chunk_id)

    def neighbors(self, chunk_id, before=1, after=1):
        return self.pipeline.neighbors(chunk_id, before, after)

    def list_documents(self):
        return self.pipeline.list_documents()

