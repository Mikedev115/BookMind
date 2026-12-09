"""`bookmind ask` — one question, one answer, on the command line.

Local by default (this process loads the index and the provider); with a service running
it goes through `/v1/ask` instead, so the store is only ever opened by its owner.
"""
import json
import urllib.error
from typing import Any, Dict, List, Tuple

from bookmind.cli import common

EXIT_NO_INDEX = 3
EXIT_PROVIDER = 4


class _ServiceError(RuntimeError):
    """The service answered with an error the person can read (a 502 from the agent, a 503)."""


def _remote(url: str, args, query: str, history: List[Dict[str, str]]) -> Tuple[str, List[Dict[str, Any]], Dict[str, Any]]:
    body: Dict[str, Any] = {"query": query, "history": history}
    if getattr(args, "provider", None):
        body["provider"] = args.provider
    if getattr(args, "model", None):
        body["model"] = args.model
    try:
        result = common.post_json(url + "/v1/ask", body, timeout=1800)
    except urllib.error.HTTPError as e:
        detail = ""
        try:
            detail = (json.loads(e.read().decode("utf-8")) or {}).get("detail") or ""
        except Exception:  # noqa: BLE001 - a body that is not JSON is still an error to report
            pass
        if e.code == 502:            # /v1/ask answers 502 only when the agent could not reach its provider
            raise _ProviderError(detail or "service ตอบ 502") from e
        raise _ServiceError(f"service ตอบ {e.code}: {detail or e.reason}") from e
    except (urllib.error.URLError, OSError) as e:
        raise _ServiceError(f"ต่อ service ที่ {url} ไม่ได้ ({getattr(e, 'reason', e)})") from e
    return result.get("answer") or "", result.get("sources") or [], result


def _local(args, query: str, history: List[Dict[str, str]]) -> Tuple[str, List[Dict[str, Any]], Dict[str, Any]]:
    from bookmind.agent.runner import run_agent
    from bookmind.api.chat_service import chat_service

    chat_service.get_searcher()          # no index -> FileNotFoundError, before any model call
    parts: List[str] = []
    sources: List[Dict[str, Any]] = []
    meta: Dict[str, Any] = {}
    for event in run_agent(query, chat_history=history or None, provider=getattr(args, "provider", None),
                           model=getattr(args, "model", None), get_searcher=chat_service.get_searcher):
        kind = event.get("type")
        if kind == "token":
            parts.append(event.get("text") or "")
        elif kind == "sources":
            sources = event.get("sources") or []
        elif kind == "done":
            meta = {"steps": event.get("steps"), "usage": event.get("usage"), "finish": event.get("finish")}
        elif kind == "error":
            raise _ProviderError(event.get("message") or "ผู้ให้บริการตอบไม่สำเร็จ")
    return "".join(parts).strip(), sources, meta


class _ProviderError(RuntimeError):
    pass


def ask(query: str, args, history: List[Dict[str, str]] = None) -> Tuple[str, List[Dict[str, Any]], Dict[str, Any], int]:
    """One turn. Returns (answer, sources, meta, exit code); the caller prints."""
    history = list(history or [])
    url = "" if getattr(args, "local", False) else common.service_url(args)
    try:
        answer, sources, meta = (_remote(url, args, query, history) if url
                                 else _local(args, query, history))
    except FileNotFoundError:
        print("ยังไม่มี index — สร้างด้วย `bookmind index` ก่อน (หรือ `bookmind index --via <service>`)")
        return "", [], {}, EXIT_NO_INDEX
    except _ServiceError as e:
        print(str(e))
        return "", [], {}, 1
    except _ProviderError as e:
        print(f"ผู้ให้บริการ LLM ใช้งานไม่ได้: {e}")
        print("   เปิด llama.cpp/Ollama หรือตั้ง provider ใน Settings แล้วลองใหม่")
        return "", [], {}, EXIT_PROVIDER
    except Exception as e:  # noqa: BLE001 - the person gets one line, not a traceback
        print(f"ถามไม่สำเร็จ: {type(e).__name__}: {e}")
        return "", [], {}, 1
    return answer, sources, meta, 0


def _print(answer: str, sources: List[Dict[str, Any]], meta: Dict[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps({"answer": answer, "sources": sources, **meta}, ensure_ascii=False, indent=2))
        return
    print(answer)
    if sources:
        print("\nแหล่งอ้างอิง:")
        for s in sources:
            print(f"  [{s.get('rank')}] {s.get('title') or 'ไม่ระบุ'}")


def run(args) -> int:
    query = (getattr(args, "query", None) or "").strip()
    if not query:
        print("ต้องระบุคำถาม: bookmind ask \"...\"")
        return 2
    answer, sources, meta, code = ask(query, args)
    if code == 0:
        _print(answer, sources, meta, bool(getattr(args, "json", False)))
    return code
