"""
ChatService - bridge between the API layer and the agent runner.

One path only: `run_agent_stream` runs the synchronous `core.agent.runner.run_agent`
generator in a worker thread and relays its event dicts to asyncio through a queue,
so tokens reach the browser as they are produced. When the consumer goes away
(SSE client disconnect / Stop button) the `cancel` event is set and the runner stops.

`get_searcher` keeps the lazy RAGSearcher used by the agent's book tools and by admin/ingestor.
"""
import asyncio
import logging
import os
import threading
from typing import Any, AsyncIterator, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

# Overridable in tests: services.chat_service.run_agent = fake_generator_function
run_agent: Optional[Callable[..., Any]] = None

_SENTINEL = object()


def _resolve_run_agent() -> Callable[..., Any]:
    if run_agent is not None:
        return run_agent
    from bookmind.agent.runner import run_agent as real_run_agent
    return real_run_agent


class ChatService:
    def __init__(self):
        # Lazy: the embedding/reranker models are not loaded at import or server start.
        self._searcher = None
        self._searcher_lock = threading.Lock()

    @property
    def searcher(self):
        if self._searcher is None:
            with self._searcher_lock:
                if self._searcher is None:
                    from bookmind.rag.service import RAGSearcher
                    searcher = RAGSearcher()
                    searcher.load_index()   # FileNotFoundError when no index has been built yet
                    self._searcher = searcher
        return self._searcher

    def get_searcher(self):
        return self.searcher

    def reload_searcher(self) -> bool:
        """
        Call after the index on disk changed (a document was ingested or deleted).
        Safe before any searcher exists: the first upload on a fresh install has no index to load yet.
        Returns False when the new index could not be loaded (the previous one stays active).
        """
        from bookmind import config
        from bookmind.rag.index_meta import IndexPaths
        with self._searcher_lock:
            if not os.path.exists(IndexPaths(config.STORAGE_DIR, config.INDEX_NAME).store):
                self._searcher = None        # last document deleted: the tools report "no index" again
                return True
            searcher = self._searcher
        if searcher is None:
            try:
                _ = self.searcher            # first index ever built: load it now
                return True
            except Exception as e:
                logger.error("Index could not be loaded: %s", e)
                return False
        return searcher.reload_index()

    async def run_agent_stream(
        self,
        query: str,
        *,
        chat_history: Optional[List[Dict[str, Any]]] = None,
        provider: str,
        model: Optional[str] = None,
        persona_id: str = "default",
        use_web_search: bool = False,
        attachment_path: Optional[str] = None,
        attachment_name: Optional[str] = None,
        chat_id: Optional[str] = None,
        max_steps: int = 0,
        cancel: Optional[threading.Event] = None,
    ) -> AsyncIterator[Dict[str, Any]]:
        """Yield the agent's event dicts as they are produced (see core/agent/runner.py)."""
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()
        cancel = cancel or threading.Event()

        def put(item):
            try:
                loop.call_soon_threadsafe(queue.put_nowait, item)
            except RuntimeError:
                pass  # loop already closed

        def worker():
            gen = None
            try:
                fn = _resolve_run_agent()
                gen = fn(
                    query,
                    chat_history=chat_history or [],
                    provider=provider,
                    model=model,
                    persona_id=persona_id,
                    use_web_search=use_web_search,
                    attachment_path=attachment_path,
                    attachment_name=attachment_name,
                    chat_id=chat_id,
                    get_searcher=self.get_searcher,
                    max_steps=max_steps,
                    cancel=cancel,
                )
                for event in gen:
                    put(event)
                    if cancel.is_set():
                        break
            except BaseException as e:  # noqa: BLE001 - relay everything to the consumer
                logger.exception("agent run failed")
                put({"type": "error", "message": f"{type(e).__name__}: {e}"})
            finally:
                close = getattr(gen, "close", None)
                if close:
                    try:
                        close()
                    except Exception:
                        pass
                put(_SENTINEL)

        thread = threading.Thread(target=worker, name="agent-run", daemon=True)
        thread.start()
        try:
            while True:
                item = await queue.get()
                if item is _SENTINEL:
                    break
                yield item
        finally:
            # Normal end: harmless. Disconnect/cancel/aclose: tells the runner to stop.
            cancel.set()


# Global instance
chat_service = ChatService()
