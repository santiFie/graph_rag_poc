"""LLM de LlamaIndex sobre OpenRouter, con reintentos, caché y telemetría por etapa.

Reemplaza a `fallback_llm.py` (que queda solo porque `notebooks/main.ipynb` lo importa).
Por qué un único proveedor: el fallback cambiaba de modelo según quién respondiera, y eso
mezcla calidades y costos distintos en un mismo experimento. Acá el modelo es siempre el mismo.

Alternativa descartada: `llama-index-llms-openrouter`. Funciona, pero no registra costo por
etapa ni expone los reintentos, que es justo lo que esta PoC necesita medir.
"""

import asyncio
import json
import logging
import os
import random
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import asdict
from typing import Any, AsyncGenerator, Coroutine, Dict, Optional, Sequence

import httpx
from llama_index.core.base.llms.types import (
    ChatMessage, ChatResponse, ChatResponseAsyncGen, ChatResponseGen,
    CompletionResponse, CompletionResponseAsyncGen, CompletionResponseGen,
    LLMMetadata, MessageRole,
)
from llama_index.core.bridge.pydantic import Field, PrivateAttr
from llama_index.core.llms.callbacks import llm_chat_callback, llm_completion_callback
from llama_index.core.llms.llm import LLM

from .cache import DiskCache
from .telemetry import LLMCallRecord, Telemetry, current_stage

logger = logging.getLogger("graphrag.llm")

API_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-oss-120b"
# Un mismo modelo lo sirven muchos proveedores, con distinta precisión, precio y latencia. Se fija
# uno para que las corridas sean comparables. Si se cambia, correr `scripts/check_llm.py`:
# `google-vertex` descartaba a veces los últimos tokens e igual informaba finish_reason="stop".
DEFAULT_PROVIDER = "crusoe"

# Transitorios: reintentar puede ayudar. Los demás 4xx (400 pedido inválido, 401 key inválida,
# 402 sin créditos, 404 modelo inexistente) fallarían igual, así que cortan de inmediato.
RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504, 520, 522, 524, 529}


class OpenRouterError(RuntimeError):
    """Falla de una llamada. `retryable` indica si tiene sentido reintentar."""

    def __init__(self, message: str, *, retryable: bool, status: Optional[int] = None,
                 retry_after: Optional[float] = None, data: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.retryable = retryable
        self.status = status
        self.retry_after = retry_after
        self.data = data or {}  # respuesta recibida, si hubo: puede traer costo


def _error_from_payload(error: Any, data: Optional[Dict[str, Any]] = None) -> OpenRouterError:
    """OpenRouter puede devolver HTTP 200 con el error del proveedor dentro del JSON."""
    error = error if isinstance(error, dict) else {"message": str(error)}
    code = error.get("code")
    status = int(code) if str(code).isdigit() else None
    return OpenRouterError(
        f"error del proveedor ({code}): {str(error.get('message'))[:300]}",
        retryable=status is None or status in RETRYABLE_STATUS, status=status, data=data,
    )


def _error_from_response(resp: httpx.Response) -> OpenRouterError:
    try:
        retry_after = float(resp.headers.get("retry-after", ""))
    except ValueError:  # ausente o en formato fecha
        retry_after = None
    return OpenRouterError(
        f"HTTP {resp.status_code}: {resp.text[:300]}",
        # Hay un 402 transitorio: el saldo alcanza, pero está reservado por llamadas en curso.
        retryable=resp.status_code in RETRYABLE_STATUS or "in_flight_budget_exhausted" in resp.text,
        status=resp.status_code, retry_after=retry_after,
    )


def openrouter_client(timeout: float, transport: Optional[httpx.AsyncBaseTransport] = None) -> httpx.AsyncClient:
    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not key:
        raise RuntimeError("Falta OPENROUTER_API_KEY en el entorno o en .env")
    return httpx.AsyncClient(timeout=timeout, transport=transport, headers={"Authorization": f"Bearer {key}"})


def backoff(attempt: int, retry_after: Optional[float], base: float = 1.0, maximum: float = 60.0) -> float:
    """Espera antes de reintentar: exponencial con jitter (1s, 2s, 4s... más un azar).

    El azar evita que muchas corrutinas que recibieron 429 juntas reintenten todas a la vez.
    Si el servidor indica `Retry-After`, se respeta como mínimo.
    """
    wait = max(base * 2 ** (attempt - 1), retry_after or 0.0) + random.uniform(0, base)
    return min(wait, maximum)


def _run_sync(coro: Coroutine) -> Any:
    """Ejecuta una corrutina desde código síncrono, también dentro de Jupyter.

    Jupyter ya tiene un event loop activo y ahí `asyncio.run` falla. En ese caso se usa otro
    hilo, copiando el contexto para no perder la etapa de telemetría.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(copy_context().run, asyncio.run, coro).result()


class OpenRouterLLM(LLM):
    """LLM de chat vía OpenRouter. La API key se lee de `OPENROUTER_API_KEY`."""

    model: str = Field(
        default_factory=lambda: os.environ.get("OPENROUTER_MODEL", DEFAULT_MODEL),
        description="ID del modelo en OpenRouter.",
    )
    temperature: float = Field(default=0.0)
    provider: Optional[str] = Field(
        default_factory=lambda: os.environ.get("OPENROUTER_PROVIDER", DEFAULT_PROVIDER) or None,
        description="Único proveedor permitido, sin fallback. None = que elija OpenRouter.",
    )
    # OpenRouter reserva crédito por la salida MÁXIMA de cada llamada en curso. Sin tope serían
    # ~118.000 tokens por llamada, y unas decenas en paralelo agotan el saldo disponible (402).
    max_tokens: Optional[int] = Field(
        default=16384, description="Tope de tokens de salida, incluido el razonamiento.")
    context_window: int = Field(default=131072, description="Ventana de contexto del modelo.")
    timeout: float = Field(default=180.0, description="Segundos totales por intento.")
    max_retries: int = Field(default=5, description="Reintentos además del primer intento.")
    backoff_base: float = Field(default=1.0, description="Espera inicial en segundos.")
    backoff_max: float = Field(default=60.0, description="Espera máxima en segundos.")
    extra_body: Dict[str, Any] = Field(
        default_factory=dict,
        description="Parámetros extra de OpenRouter, ej. {'reasoning': {'effort': 'low'}}.",
    )
    log_content: bool = Field(default=False, description="Guardar prompt y respuesta en el log.")
    telemetry: Telemetry = Field(default_factory=Telemetry, exclude=True)
    cache: Optional[DiskCache] = Field(
        default_factory=DiskCache, exclude=True, description="None desactiva la caché.")
    refresh: bool = Field(default=False, description="Ignorar lo cacheado y volver a generar.")
    sample: int = Field(
        default=0, description="Otro número = otra respuesta para el mismo pedido (medir variabilidad).")

    _transport: Optional[httpx.AsyncBaseTransport] = PrivateAttr(default=None)  # para tests

    @classmethod
    def class_name(cls) -> str:
        return "OpenRouterLLM"

    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(
            context_window=self.context_window,
            num_output=self.max_tokens or 4096,
            is_chat_model=True,
            # False: LlamaIndex pide JSON en el prompt y lo parsea, sin tool calling nativo.
            is_function_calling_model=False,
            model_name=self.model,
        )

    # ------------------------------------------------------------------ helpers

    def _build_body(self, messages: Sequence[ChatMessage], **kwargs: Any) -> Dict[str, Any]:
        body: Dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": MessageRole(m.role).value, "content": m.content or ""} for m in messages
            ],
            "temperature": self.temperature,
        }
        if self.provider:
            body["provider"] = {"only": [self.provider]}
        if self.max_tokens:
            body["max_tokens"] = self.max_tokens
        body.update(self.extra_body)
        body.update(kwargs)
        return body

    def _client(self) -> httpx.AsyncClient:
        return openrouter_client(self.timeout, self._transport)

    def _record(self, *, call_id: str, attempt: int, status: str, started: float,
                body: Dict[str, Any], data: Dict[str, Any], text: Optional[str] = None,
                error: Optional[Exception] = None, ttft: Optional[float] = None) -> LLMCallRecord:
        usage = data.get("usage") or {}
        choice = (data.get("choices") or [{}])[0]
        rec = LLMCallRecord(
            call_id=call_id, attempt=attempt, stage=current_stage(), model=body["model"],
            status=status, latency_s=round(time.perf_counter() - started, 3),
            model_used=data.get("model"), provider=data.get("provider"),
            generation_id=data.get("id"), finish_reason=choice.get("finish_reason"),
            http_status=getattr(error, "status", None) if error else 200,
            error=f"{type(error).__name__}: {error}"[:400] if error else None,
            prompt_tokens=usage.get("prompt_tokens") or 0,
            completion_tokens=usage.get("completion_tokens") or 0,
            reasoning_tokens=(usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0,
            cached_tokens=(usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0,
            cost_usd=usage.get("cost"),
            original_cost_usd=usage.get("cost"),
            time_to_first_token_s=ttft,
            prompt=json.dumps(body["messages"], ensure_ascii=False) if self.log_content else None,
            response=text if self.log_content else None,
        )
        self.telemetry.record(rec)
        if status == "ok":
            cost = "desconocido" if rec.cost_usd is None else f"${rec.cost_usd:.6f}"
            logger.info(
                "[%s] ok %s vía %s | %.2fs | %d→%d tokens | %s",
                rec.stage, rec.model_used or rec.model, rec.provider, rec.latency_s,
                rec.prompt_tokens, rec.completion_tokens, cost,
            )
            if rec.finish_reason == "length":
                logger.warning("[%s] respuesta truncada por límite de tokens", rec.stage)
        else:
            logger.log(
                logging.WARNING if status == "retry" else logging.ERROR,
                "[%s] %s intento %d | %.2fs | %s",
                rec.stage, status, attempt, rec.latency_s, rec.error,
            )
        return rec

    def _from_cache(self, body: Dict[str, Any], key: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Busca la respuesta cruda en la caché y registra el acierto en la telemetría."""
        entry = self.cache.get(current_stage(), key)
        if entry is None:
            return None
        rec = LLMCallRecord(**{
            **entry["meta"], "call_id": uuid.uuid4().hex[:12], "attempt": 0, "status": "cached",
            "stage": current_stage(), "timestamp": "", "cost_usd": 0.0,
        })
        data = entry["value"]
        if self.log_content:
            rec.prompt = json.dumps(body["messages"], ensure_ascii=False)
            rec.response = data["choices"][0]["message"]["content"]
        self.telemetry.record(rec)
        logger.info("[%s] desde caché %s", rec.stage, rec.model_used or rec.model)
        return data

    async def _handle_failure(self, exc: Exception, **ctx: Any) -> None:
        """Registra la falla y espera para reintentar, o la relanza si es definitiva."""
        # Los errores de red y timeouts siempre se consideran transitorios.
        retry = getattr(exc, "retryable", True) and ctx["attempt"] <= self.max_retries
        self._record(status="retry" if retry else "error", error=exc,
                     data=getattr(exc, "data", {}), **ctx)
        if not retry:
            if isinstance(exc, OpenRouterError):
                raise exc
            raise OpenRouterError(f"{type(exc).__name__}: {exc}", retryable=True) from exc
        await asyncio.sleep(
            backoff(ctx["attempt"], getattr(exc, "retry_after", None), self.backoff_base, self.backoff_max))

    # ------------------------------------------------------------------ llamada normal

    async def _post(self, body: Dict[str, Any]) -> Dict[str, Any]:
        """Un intento HTTP. Devuelve el JSON, o lanza un error clasificado."""
        # `asyncio.timeout` limita el tiempo TOTAL. El timeout de httpx es entre lecturas, y
        # OpenRouter manda espacios en blanco para mantener viva la conexión: podría no saltar.
        async with asyncio.timeout(self.timeout), self._client() as client:
            resp = await client.post(API_URL, json=body)
        if resp.status_code != 200:
            raise _error_from_response(resp)
        try:
            data = resp.json()
        except json.JSONDecodeError as e:  # respuesta cortada: pasó en main.ipynb
            raise OpenRouterError(f"JSON inválido: {e}", retryable=True, status=200) from e
        if data.get("error"):
            raise _error_from_payload(data["error"], data)
        choice = (data.get("choices") or [{}])[0]
        if choice.get("error"):
            raise _error_from_payload(choice["error"], data)
        if not (choice.get("message") or {}).get("content"):
            reason = choice.get("finish_reason")
            # Con "length" el modelo gastó todo el presupuesto (p. ej. razonando): repetir da igual.
            raise OpenRouterError(f"respuesta vacía (finish_reason={reason})",
                                  retryable=reason != "length", status=200, data=data)
        return data

    async def _request(self, messages: Sequence[ChatMessage], **kwargs: Any) -> Dict[str, Any]:
        """Llamada lógica: usa la caché o repite `_post` hasta tener éxito o agotar los reintentos.

        La clave es el pedido completo, así cualquier cambio de prompt, modelo o parámetro genera
        otra entrada. Se guarda la respuesta cruda: corregir un parser no obliga a pagar de nuevo.
        """
        body = self._build_body(messages, **kwargs)
        key = {"request": body, "sample": self.sample}
        if self.cache and not self.refresh and (hit := self._from_cache(body, key)):
            return hit
        call_id = uuid.uuid4().hex[:12]
        attempt = 0
        while True:
            attempt += 1
            ctx = dict(call_id=call_id, attempt=attempt, started=time.perf_counter(), body=body)
            try:
                data = await self._post(body)
            except (OpenRouterError, httpx.TransportError, TimeoutError) as e:
                await self._handle_failure(e, **ctx)
                continue
            rec = self._record(status="ok", data=data,
                               text=data["choices"][0]["message"]["content"], **ctx)
            # Una respuesta truncada no se guarda: quedaría incompleta para siempre.
            if self.cache and rec.finish_reason != "length":
                meta = {**asdict(rec), "prompt": None, "response": None}
                self.cache.put(rec.stage, key, data, meta=meta)
            return data

    @llm_chat_callback()
    async def achat(self, messages: Sequence[ChatMessage], **kwargs: Any) -> ChatResponse:
        data = await self._request(messages, **kwargs)
        text = data["choices"][0]["message"]["content"]
        return ChatResponse(message=ChatMessage(role=MessageRole.ASSISTANT, content=text), raw=data)

    @llm_completion_callback()
    async def acomplete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> CompletionResponse:
        data = await self._request([ChatMessage(role=MessageRole.USER, content=prompt)], **kwargs)
        return CompletionResponse(text=data["choices"][0]["message"]["content"], raw=data)

    @llm_chat_callback()
    def chat(self, messages: Sequence[ChatMessage], **kwargs: Any) -> ChatResponse:
        data = _run_sync(self._request(messages, **kwargs))
        text = data["choices"][0]["message"]["content"]
        return ChatResponse(message=ChatMessage(role=MessageRole.ASSISTANT, content=text), raw=data)

    @llm_completion_callback()
    def complete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> CompletionResponse:
        data = _run_sync(self._request([ChatMessage(role=MessageRole.USER, content=prompt)], **kwargs))
        return CompletionResponse(text=data["choices"][0]["message"]["content"], raw=data)

    # ------------------------------------------------------------------ streaming (solo async)

    async def _stream(self, messages: Sequence[ChatMessage], **kwargs: Any) -> AsyncGenerator[ChatResponse, None]:
        """No usa la caché. Solo reintenta antes del primer token: después, el texto ya emitido se duplicaría."""
        body = self._build_body(messages, stream=True, **kwargs)
        call_id = uuid.uuid4().hex[:12]
        attempt = 0
        while True:
            attempt += 1
            started = time.perf_counter()
            ctx = dict(call_id=call_id, attempt=attempt, started=started, body=body)
            text, ttft, data = "", None, {}
            try:
                async with self._client() as client, client.stream("POST", API_URL, json=body) as resp:
                    if resp.status_code != 200:
                        await resp.aread()
                        raise _error_from_response(resp)
                    async for line in resp.aiter_lines():
                        if not line.startswith("data: ") or line == "data: [DONE]":
                            continue
                        chunk = json.loads(line[6:])
                        if chunk.get("error"):
                            raise _error_from_payload(chunk["error"], {**data, **chunk})
                        # Se conserva lo último de cada campo; `usage` llega en el chunk final.
                        choices = chunk.get("choices") or []
                        data.update({k: v for k, v in chunk.items() if v and k != "choices"})
                        if choices and choices[0].get("finish_reason"):
                            data["choices"] = choices
                        delta = (choices[0].get("delta") or {}).get("content") if choices else None
                        if delta:
                            ttft = ttft or round(time.perf_counter() - started, 3)
                            text += delta
                            yield ChatResponse(
                                message=ChatMessage(role=MessageRole.ASSISTANT, content=text), delta=delta)
                if not text:
                    raise OpenRouterError("stream vacío", retryable=True, status=200, data=data)
            except (OpenRouterError, httpx.TransportError, json.JSONDecodeError) as e:
                if text:
                    self._record(status="error", error=e, data=data, text=text, ttft=ttft, **ctx)
                    raise
                await self._handle_failure(e, **ctx)
                continue
            self._record(status="ok", data=data, text=text, ttft=ttft, **ctx)
            return

    @llm_chat_callback()
    async def astream_chat(self, messages: Sequence[ChatMessage], **kwargs: Any) -> ChatResponseAsyncGen:
        return self._stream(messages, **kwargs)

    @llm_completion_callback()
    async def astream_complete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> CompletionResponseAsyncGen:
        async def gen() -> AsyncGenerator[CompletionResponse, None]:
            async for r in self._stream([ChatMessage(role=MessageRole.USER, content=prompt)], **kwargs):
                yield CompletionResponse(text=r.message.content or "", delta=r.delta)
        return gen()

    @llm_chat_callback()
    def stream_chat(self, messages: Sequence[ChatMessage], **kwargs: Any) -> ChatResponseGen:
        raise NotImplementedError("Streaming síncrono no soportado: usar astream_chat")

    @llm_completion_callback()
    def stream_complete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> CompletionResponseGen:
        raise NotImplementedError("Streaming síncrono no soportado: usar astream_complete")
