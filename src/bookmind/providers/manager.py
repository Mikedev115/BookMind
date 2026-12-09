"""
LLM manager — ทางเข้าเดียวของชั้น LLM

provider = id string ใน registry (ทั้ง preset และ custom) — ProviderName (enum เดิม) ใช้ได้เช่นกัน
เพิ่ม vendor ใหม่ = เพิ่มรายการใน registry (preset หรือ custom provider ผ่านหน้า /providers) ไม่ต้องแก้ไฟล์นี้
"""
import logging
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, Generator, List, Optional

from bookmind.providers.registry import Provider, ProviderRegistry, registry as default_registry
from bookmind.providers.shared.base import BaseLLMClient
from bookmind.providers.shared.response import LLMResponse, LLMStreamChunk
from bookmind.providers.shared.tool_stream import LLMError, StepChunk
from bookmind.providers.shared.types import GenerationConfig, Message, ToolSpec, provider_id as _pid

logger = logging.getLogger(__name__)


class LLMManager:
    def __init__(self, registry: Optional[ProviderRegistry] = None):
        self.registry = registry or default_registry

    # ── client factory ──
    def _provider(self, provider) -> Provider:
        pid = _pid(provider)
        p = self.registry.get(pid)
        if p is None:
            raise LLMError(f"ไม่พบ provider '{pid}' (เพิ่มได้ที่หน้า Providers)", retryable=False)
        if not p.enabled:
            raise LLMError(f"provider '{pid}' ถูกปิดการใช้งานอยู่", retryable=False)
        return p

    def _build_client(self, p: Provider, model_name: Optional[str]) -> BaseLLMClient:
        keys = self.registry.key_manager(p)
        kind = p.preset.get("client")
        headers = p.preset["headers"]() if p.preset.get("headers") else {}

        if kind == "llamacpp":
            from bookmind.providers.llamacpp.client import LlamaCppClient
            return LlamaCppClient(model_name=model_name, base_url=p.base_url, key_manager=keys)
        if kind == "ollama":
            from bookmind.providers.ollama.client import OllamaClient
            return OllamaClient(provider_id=p.id, base_url=p.base_url, model_name=model_name, key_manager=keys, headers=headers)

        common = dict(provider_id=p.id, base_url=p.base_url, model_name=model_name, key_manager=keys, headers=headers)
        if p.api_format == "anthropic-messages":
            from bookmind.providers.anthropic_messages.client import AnthropicMessagesClient
            return AnthropicMessagesClient(**common)
        if p.api_format == "openai-responses":
            from bookmind.providers.openai_responses.client import OpenAIResponsesClient
            return OpenAIResponsesClient(**common)
        from bookmind.providers.openai_chat.client import OpenAIChatClient
        return OpenAIChatClient(**common)

    def _client(self, provider, model_name: Optional[str] = None, resolve_model: bool = True) -> BaseLLMClient:
        p = self._provider(provider)
        model = (model_name or "").strip() or None
        if model is None and resolve_model:
            model = self.default_model(p.id)
        if model is None and resolve_model:
            model = self._discover_first_model(p)
        return self._build_client(p, model)

    def _discover_first_model(self, p: Provider) -> Optional[str]:
        """provider ไม่มีโมเดลเริ่มต้น → ถาม /models ตอนใช้งานแล้วเอาตัวแรก (ไม่เดาชื่อเอง)"""
        try:
            models = self.refresh_models(p.id)
            return models[0] if models else None
        except Exception:
            return None

    # ── defaults (ตั้งผ่านหน้าตั้งค่า → DB settings: gen_provider / gen_model) ──
    def _setting(self, key: str) -> Optional[str]:
        try:
            val = self.registry.db.get_setting(key)
            return val.strip() if isinstance(val, str) and val.strip() else None
        except Exception:
            return None

    def default_provider(self) -> str:
        return (
            self._setting("gen_provider")
            or os.getenv("DEFAULT_PROVIDER", "").strip().lower()
            or "llamacpp"
        ).lower()

    def default_model(self, provider=None) -> Optional[str]:
        """โมเดลเริ่มต้น — ถ้า provider คือ gen_provider ใช้ gen_model; ไม่งั้นใช้ค่าของ provider นั้น"""
        pid = _pid(provider) if provider else self.default_provider()
        chosen = self._setting("gen_model")
        if chosen and pid == self.default_provider():
            return chosen
        p = self.registry.get(pid)
        return self.registry.default_model(p) if p else None

    # ── generation ──
    def generate(
        self,
        provider,
        messages: List[Message],
        model_name: Optional[str] = None,
        config: Optional[GenerationConfig] = None,
    ) -> LLMResponse:
        return self._client(provider, model_name).generate(messages, config)

    def generate_stream(
        self,
        provider,
        messages: List[Message],
        model_name: Optional[str] = None,
        config: Optional[GenerationConfig] = None,
    ) -> Generator[LLMStreamChunk, None, None]:
        return self._client(provider, model_name).generate_stream(messages, config)

    def chat_stream(
        self,
        provider,
        messages: List[Message],
        tools: Optional[List[ToolSpec]] = None,
        model_name: Optional[str] = None,
        config: Optional[GenerationConfig] = None,
    ) -> Generator[StepChunk, None, None]:
        """1 step ของ agent loop: stream ผลลัพธ์ (text / reasoning / tool_call / finish) — error เป็น LLMError"""
        return self._client(provider, model_name).chat_stream(messages, tools, config)

    # ── models ──
    def _filter_models(self, p: Provider, models: List[str]) -> List[str]:
        pattern = p.preset.get("model_filter")
        if not pattern:
            return models
        return [m for m in models if not re.search(pattern, m, re.IGNORECASE)]

    def refresh_models(self, provider) -> List[str]:
        """ถาม /models ของ provider แล้วแคชลง registry — โยน LLMError เมื่อถามไม่ได้"""
        p = self._provider(provider)
        client = self._client(p.id, resolve_model=False)
        models = self._filter_models(p, client.fetch_models())
        self.registry.set_fetched_models(p.id, models)
        return models

    def list_models(self, provider) -> List[str]:
        """รายชื่อโมเดลของ provider: manual + แคช; แคชว่าง/เก่า → ถามสดแล้วเก็บ (ล้มเหลว = คืนที่มี ไม่โยน)"""
        try:
            p = self.registry.get(_pid(provider))
            if p is None:
                return []
            local = bool(p.preset.get("client") or p.preset.get("local"))
            if p.available and (local or self.registry.models_stale(p)):
                try:
                    self.refresh_models(p.id)
                except Exception as e:
                    logger.info("list_models(%s): %s", p.id, e)
            p = self.registry.get(p.id)
            return p.models if p else []
        except Exception as e:
            logger.error("Error listing models for %s: %s", provider, e)
            return []

    def get_all_available_models(self) -> Dict[str, List[str]]:
        """{provider_id: [model, ...]} ของทุก provider ที่เปิดและพร้อมใช้ (มีคีย์ หรือไม่ต้องใช้คีย์)"""
        providers = [p for p in self.registry.list() if p.available]
        if not providers:
            return {}
        with ThreadPoolExecutor(max_workers=min(8, len(providers))) as pool:
            results = list(pool.map(lambda p: self.list_models(p.id), providers))
        return {p.id: models for p, models in zip(providers, results)}

    def test_connection(self, provider) -> Dict[str, Any]:
        """ตรวจการเชื่อมต่อ/คีย์แบบถูก ๆ ด้วยการถาม /models — คืน {ok, message(ไทย), latency_ms, model_count}"""
        pid = _pid(provider)
        p = self.registry.get(pid)
        if p is None:
            return {"ok": False, "message": "ไม่พบ provider นี้"}
        if p.requires_key and not p.has_key:
            return {"ok": False, "message": "ยังไม่ได้ใส่ API key ของ provider นี้"}
        start = time.perf_counter()
        try:
            client = self._build_client(p, None)
            models = self._filter_models(p, client.fetch_models())
        except LLMError as e:
            ms = round((time.perf_counter() - start) * 1000)
            msg = str(e)
            # 404 บน /models = ปลายทางนี้ไม่มี endpoint รายการโมเดล (ยังใช้งานได้ถ้ากรอกโมเดลเอง)
            if "(404)" in msg:
                return {"ok": True, "message": "เชื่อมต่อปลายทางได้ แต่ปลายทางไม่มี /models — เพิ่มชื่อโมเดลเองได้", "latency_ms": ms, "model_count": 0}
            return {"ok": False, "message": msg, "latency_ms": ms}
        except Exception as e:  # ป้องกันไม่ให้ API ล้มเพราะ bug ของ client
            return {"ok": False, "message": f"ทดสอบไม่สำเร็จ: {type(e).__name__}: {e}"}
        ms = round((time.perf_counter() - start) * 1000)
        self.registry.set_fetched_models(p.id, models)
        return {"ok": True, "message": f"เชื่อมต่อสำเร็จ พบ {len(models)} โมเดล ({ms} ms)", "latency_ms": ms, "model_count": len(models)}


# Singleton instance
llm_manager = LLMManager()
