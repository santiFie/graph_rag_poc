import os
import json
import asyncio
from typing import Any, Dict, List, Optional, Sequence, AsyncGenerator

import httpx
from llama_index.core.llms.llm import LLM
from llama_index.core.base.llms.types import (
    ChatMessage, ChatResponse, ChatResponseGen, ChatResponseAsyncGen,
    CompletionResponse, CompletionResponseGen, CompletionResponseAsyncGen,
    LLMMetadata, MessageRole,
)
from llama_index.core.bridge.pydantic import Field
from llama_index.core.llms.callbacks import llm_chat_callback, llm_completion_callback

from dotenv import load_dotenv
load_dotenv()  # Load environment variables from .env file

PROVIDER_CONFIGS = [
    {
        "name": "groq",
        "base_url": "https://api.groq.com/openai/v1",
        "api_key_env": "GROQ_API_KEY",
        "model": "openai/gpt-oss-120b",
    },
    {
        "name": "nvidia",
        "base_url": "https://integrate.api.nvidia.com/v1",
        "api_key_env": "NVIDIA_API_KEY",
        "model": "meta/llama-3.1-70b-instruct",
    },
    {
        "name": "openrouter",
        "base_url": "https://openrouter.ai/api/v1",
        "api_key_env": "OPENROUTER_API_KEY",
        "model": "nvidia/nemotron-3-ultra-550b-a55b:free",
    },
]


class FallbackLLM(LLM):
    """LLM with automatic provider fallback (Groq -> NVIDIA -> OpenRouter).

    Uses OpenAI-compatible API directly (no LiteLLM dependency).
    """

    providers: List[Dict[str, Any]] = Field(
        default_factory=lambda: PROVIDER_CONFIGS,
        description="Providers to try in order. Each must have: name, base_url, api_key_env, model.",
    )
    temperature: float = Field(default=0.0, description="Temperature for generation.")
    max_tokens: Optional[int] = Field(default=None, description="Max tokens to generate.")
    timeout: float = Field(default=60.0, description="Timeout per provider call.")

    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(
            context_window=128000,
            num_output=4096,
            is_chat_model=True,
            is_function_calling_model=False,
            model_name="fallback-llm",
            system_role=MessageRole.SYSTEM,
        )

    def _enrich_providers(self) -> List[Dict[str, Any]]:
        """Inject api_key from env into each provider, skip those without key."""
        enriched = []
        for p in self.providers:
            key = os.environ.get(p["api_key_env"], "")
            if not key:
                print(f"  [FallbackLLM] {p['name']}: saltado (API key no configurada)")
                continue
            enriched.append({**p, "api_key": key})
            print(f"  [FallbackLLM] {p['name']}: disponible (modelo {p['model']})")
        return enriched

    # ------------------------------------------------------------------
    #  Serialization helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _messages_to_openai(messages: Sequence[ChatMessage]) -> List[Dict[str, str]]:
        result: List[Dict[str, str]] = []
        for msg in messages:
            role = msg.role.value if isinstance(msg.role, MessageRole) else str(msg.role)
            result.append({"role": role, "content": msg.content or ""})
        return result

    @staticmethod
    def _parse_chat_response(data: Dict[str, Any]) -> ChatResponse:
        choice = data["choices"][0]
        m = choice["message"]
        return ChatResponse(
            message=ChatMessage(
                role=MessageRole(m["role"]),
                content=m.get("content", ""),
            ),
            raw=data,
        )

    # ------------------------------------------------------------------
    #  Provider HTTP call
    # ------------------------------------------------------------------

    async def _call_provider(
        self,
        provider: Dict[str, Any],
        openai_messages: List[Dict[str, str]],
        **kwargs: Any,
    ) -> ChatResponse:
        name = provider["name"]
        model = provider["model"]
        print(f"  [FallbackLLM] → intentando {name} ({model}) ...")
        url = f"{provider['base_url'].rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {provider['api_key']}",
            "Content-Type": "application/json",
        }
        body: Dict[str, Any] = {
            "model": model,
            "messages": openai_messages,
            "temperature": kwargs.get("temperature", self.temperature),
        }
        if self.max_tokens:
            body["max_tokens"] = self.max_tokens

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(url, json=body, headers=headers)
            resp.raise_for_status()
            print(f"  [FallbackLLM] ✓ {name} respondió exitosamente")
            return self._parse_chat_response(resp.json())

    async def _stream_provider(
        self,
        provider: Dict[str, Any],
        openai_messages: List[Dict[str, str]],
        **kwargs: Any,
    ) -> AsyncGenerator[str, None]:
        url = f"{provider['base_url'].rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {provider['api_key']}",
            "Content-Type": "application/json",
        }
        body: Dict[str, Any] = {
            "model": provider["model"],
            "messages": openai_messages,
            "temperature": kwargs.get("temperature", self.temperature),
            "stream": True,
        }
        if self.max_tokens:
            body["max_tokens"] = self.max_tokens

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            async with client.stream("POST", url, json=body, headers=headers) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if line.startswith("data: "):
                        payload = line[6:].strip()
                        if payload == "[DONE]":
                            break
                        yield payload

    # ------------------------------------------------------------------
    #  Sync API  (delegates to async via asyncio.run)
    # ------------------------------------------------------------------

    @llm_chat_callback()
    def chat(self, messages: Sequence[ChatMessage], **kwargs: Any) -> ChatResponse:
        return asyncio.run(self.achat(messages, **kwargs))

    @llm_completion_callback()
    def complete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> CompletionResponse:
        return asyncio.run(self.acomplete(prompt, formatted=formatted, **kwargs))

    @llm_chat_callback()
    def stream_chat(self, messages: Sequence[ChatMessage], **kwargs: Any) -> ChatResponseGen:
        raise NotImplementedError("sync stream_chat is not supported; use the async variant")

    @llm_completion_callback()
    def stream_complete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> CompletionResponseGen:
        raise NotImplementedError("sync stream_complete is not supported; use the async variant")

    # ------------------------------------------------------------------
    #  Async API  (core implementation)
    # ------------------------------------------------------------------

    @llm_chat_callback()
    async def achat(self, messages: Sequence[ChatMessage], **kwargs: Any) -> ChatResponse:
        openai_messages = self._messages_to_openai(messages)
        providers = self._enrich_providers()

        if not providers:
            raise RuntimeError(
                "No providers available. Set at least one of: "
                "GROQ_API_KEY, NVIDIA_API_KEY, OPENROUTER_API_KEY"
            )

        errors: List[str] = []
        for cfg in providers:
            try:
                return await self._call_provider(cfg, openai_messages, **kwargs)
            except httpx.HTTPStatusError as e:
                status = e.response.status_code
                detail = e.response.text[:200]
                print(f"  [FallbackLLM] ✗ {cfg['name']} falló (HTTP {status}): {detail}")
                errors.append(f"{cfg['name']} (HTTP {status}): {detail}")
            except Exception as e:
                print(f"  [FallbackLLM] ✗ {cfg['name']} falló ({type(e).__name__}): {e}")
                errors.append(f"{cfg['name']}: {type(e).__name__}: {e}")

        print(f"  [FallbackLLM] ✗ TODOS los providers fallaron")
        raise RuntimeError(f"All providers failed.\n  " + "\n  ".join(errors))

    @llm_completion_callback()
    async def acomplete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> CompletionResponse:
        messages = [ChatMessage(role=MessageRole.USER, content=prompt)]
        chat_resp = await self.achat(messages, **kwargs)
        return CompletionResponse(
            text=chat_resp.message.content or "",
            raw=chat_resp.raw,
        )

    @llm_chat_callback()
    async def astream_chat(
        self, messages: Sequence[ChatMessage], **kwargs: Any
    ) -> ChatResponseAsyncGen:
        openai_messages = self._messages_to_openai(messages)
        providers = self._enrich_providers()

        if not providers:
            raise RuntimeError("No configured providers (all API keys missing?)")

        async def _stream() -> AsyncGenerator[ChatResponse, None]:
            for cfg in providers:
                name = cfg["name"]
                model = cfg["model"]
                print(f"  [FallbackLLM] → streaming con {name} ({model}) ...")
                try:
                    full = ""
                    async for chunk_raw in self._stream_provider(cfg, openai_messages, **kwargs):
                        try:
                            data = json.loads(chunk_raw)
                        except json.JSONDecodeError:
                            continue
                        delta = data.get("choices", [{}])[0].get("delta", {})
                        content = delta.get("content", "")
                        if content:
                            full += content
                            yield ChatResponse(
                                message=ChatMessage(role=MessageRole.ASSISTANT, content=full),
                                delta=content,
                            )
                    print(f"  [FallbackLLM] ✓ {name} streaming completado")
                    return
                except Exception as e:
                    print(f"  [FallbackLLM] ✗ {name} streaming falló ({type(e).__name__}): {e}")
                    continue
            print(f"  [FallbackLLM] ✗ TODOS los providers fallaron (streaming)")
            raise RuntimeError("All providers failed for streaming")

        return _stream()

    @llm_completion_callback()
    async def astream_complete(
        self, prompt: str, formatted: bool = False, **kwargs: Any
    ) -> CompletionResponseAsyncGen:
        messages = [ChatMessage(role=MessageRole.USER, content=prompt)]

        async def _wrap() -> AsyncGenerator[CompletionResponse, None]:
            async for chunk in await self.astream_chat(messages, **kwargs):
                yield CompletionResponse(
                    text=chunk.message.content or "",
                    delta=chunk.delta,
                )

        return _wrap()
