"""Embeddings vía OpenRouter, con caché por texto, reintentos y telemetría.

Modelo: `baai/bge-m3`. Lee hasta 8.192 tokens; `bge-small-en-v1.5`, previsto al principio, lee 512
y habría ignorado el final de nuestros chunks de 600 sin avisar.
"""

import asyncio
import time
import uuid
from typing import Any, Dict, List, Optional

import httpx
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.bridge.pydantic import Field, PrivateAttr

from .cache import DiskCache
from .openrouter_llm import OpenRouterError, _error_from_payload, _error_from_response, _run_sync, backoff, openrouter_client
from .telemetry import LLMCallRecord, Telemetry, current_stage

EMBEDDINGS_URL = "https://openrouter.ai/api/v1/embeddings"
CACHE_STAGE = "embeddings"


class OpenRouterEmbedding(BaseEmbedding):
    """Guarda un vector por texto: en un lote, solo pide a la API los que faltan."""

    model_name: str = Field(default="baai/bge-m3")
    embed_batch_size: int = Field(default=32)
    provider: Optional[str] = Field(default="deepinfra", description="Único proveedor permitido.")
    timeout: float = Field(default=60.0)
    max_retries: int = Field(default=5)
    backoff_base: float = Field(default=1.0)
    telemetry: Telemetry = Field(default_factory=lambda: Telemetry("embeddings"), exclude=True)
    cache: Optional[DiskCache] = Field(default_factory=DiskCache, exclude=True)

    _transport: Optional[httpx.AsyncBaseTransport] = PrivateAttr(default=None)  # para tests

    @classmethod
    def class_name(cls) -> str:
        return "OpenRouterEmbedding"

    def _key(self, text: str) -> Dict[str, Any]:
        return {"model": self.model_name, "provider": self.provider, "text": text}

    def _record(self, **fields: Any) -> None:
        self.telemetry.record(LLMCallRecord(
            **{"attempt": 1, "stage": current_stage(), "model": self.model_name, **fields}))

    async def _post(self, texts: List[str]) -> Dict[str, Any]:
        body: Dict[str, Any] = {"model": self.model_name, "input": texts}
        if self.provider:
            body["provider"] = {"only": [self.provider]}
        async with asyncio.timeout(self.timeout), openrouter_client(self.timeout, self._transport) as client:
            resp = await client.post(EMBEDDINGS_URL, json=body)
        if resp.status_code != 200:
            raise _error_from_response(resp)
        try:
            data = resp.json()
        except ValueError as e:
            raise OpenRouterError(f"JSON inválido: {e}", retryable=True, status=200) from e
        if data.get("error"):
            raise _error_from_payload(data["error"], data)
        if len(data.get("data") or []) != len(texts):
            raise OpenRouterError("cantidad de vectores inesperada", retryable=True, status=200, data=data)
        return data

    async def _request(self, texts: List[str]) -> Dict[str, List[float]]:
        """Pide los vectores a la API, con reintentos, y los guarda en la caché."""
        call_id, attempt = uuid.uuid4().hex[:12], 0
        while True:
            attempt += 1
            started = time.perf_counter()
            try:
                data = await self._post(texts)
                break
            except (OpenRouterError, httpx.TransportError, TimeoutError) as e:
                retry = getattr(e, "retryable", True) and attempt <= self.max_retries
                self._record(call_id=call_id, attempt=attempt, status="retry" if retry else "error",
                             latency_s=round(time.perf_counter() - started, 3),
                             http_status=getattr(e, "status", None), error=f"{type(e).__name__}: {e}"[:400])
                if not retry:
                    raise
                await asyncio.sleep(backoff(attempt, getattr(e, "retry_after", None), self.backoff_base))

        latency = time.perf_counter() - started
        usage = data.get("usage") or {}
        tokens, cost = usage.get("prompt_tokens") or 0, usage.get("cost")
        self._record(call_id=call_id, attempt=attempt, status="ok", latency_s=round(latency, 3),
                     model_used=data.get("model"), provider=data.get("provider"), http_status=200,
                     prompt_tokens=tokens, cost_usd=cost, original_cost_usd=cost)
        # La API informa el uso del lote; se reparte por largo de texto para guardarlo por vector.
        total = sum(map(len, texts)) or 1
        vectors = {}
        for item in data["data"]:
            text = texts[item["index"]]
            vectors[text] = item["embedding"]
            share = len(text) / total
            if self.cache:
                self.cache.put(CACHE_STAGE, self._key(text), item["embedding"], meta={
                    "tokens": tokens * share, "latency_s": latency * share,
                    "cost_usd": None if cost is None else cost * share})
        return vectors

    async def _embed(self, texts: List[str]) -> List[List[float]]:
        unique = list(dict.fromkeys(texts))
        hits = {}
        for t in unique if self.cache else []:
            if entry := self.cache.get(CACHE_STAGE, self._key(t)):
                hits[t] = entry
        vectors = {t: e["value"] for t, e in hits.items()}
        if hits:
            metas = [e["meta"] for e in hits.values()]
            self._record(call_id=uuid.uuid4().hex[:12], attempt=0, status="cached",
                         latency_s=round(sum(m["latency_s"] for m in metas), 3),
                         prompt_tokens=round(sum(m["tokens"] for m in metas)), cost_usd=0.0,
                         original_cost_usd=sum(m["cost_usd"] or 0.0 for m in metas))
        missing = [t for t in unique if t not in vectors]
        if missing:
            vectors |= await self._request(missing)
        return [vectors[t] for t in texts]

    # bge-m3 no antepone instrucciones a la consulta: consultas y textos se tratan igual.
    async def _aget_text_embeddings(self, texts: List[str]) -> List[List[float]]:
        return await self._embed(texts)

    async def _aget_text_embedding(self, text: str) -> List[float]:
        return (await self._embed([text]))[0]

    async def _aget_query_embedding(self, query: str) -> List[float]:
        return (await self._embed([query]))[0]

    def _get_text_embeddings(self, texts: List[str]) -> List[List[float]]:
        return _run_sync(self._embed(texts))

    def _get_text_embedding(self, text: str) -> List[float]:
        return self._get_text_embeddings([text])[0]

    def _get_query_embedding(self, query: str) -> List[float]:
        return self._get_text_embeddings([query])[0]
