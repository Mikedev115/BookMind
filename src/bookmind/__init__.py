"""BookMind — a tool-calling RAG agent over your own library.

The package is layered; each layer only imports the ones below it:

    providers   LLM clients + the provider catalog      (no rag, no agent)
    rag         retrieval: index, embedder, reranker    (no providers, no agent)
    ingest      document parsers, OCR, parse cache
    platform    settings, SQLite, the file library
    agent       the loop, guards, spill, sources
    tools       what the agent can call (MCP-shaped)
    turn        one answer: phases, receipts, approval gate
    api         HTTP: /v1 for other agents, the web UI
    mcp         JSON-RPC adapter over /v1
    cli         the `bookmind` command
"""

__version__ = "6.0.0"
