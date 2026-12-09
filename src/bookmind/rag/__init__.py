"""
RAG layer: embedding, keyword retrieval, reranking, index storage.

Independent of the answering LLM: nothing in this package may import core.llm, core.agent
or LLM settings. Model slots (embedder / reranker / keyword retriever / tokenizer) are
interfaces in interfaces.py, selected by name through registry.py.
"""
