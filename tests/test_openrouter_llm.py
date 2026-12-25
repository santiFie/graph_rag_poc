"""Tests sin red ni costo: un transporte falso simula las respuestas de OpenRouter."""

import asyncio
import json

import httpx
import pytest
from pydantic import BaseModel
from llama_index.core.prompts import PromptTemplate

from src.openrouter_llm import OpenRouterError, OpenRouterLLM, backoff
from src.telemetry import Telemetry, load_records, stage


def ok(content="hola", finish="stop", **extra):
    return httpx.Response(200, json={
        "id": "gen-1", "model": "m", "provider": "P",
        "choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": finish}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.001,
                  "completion_tokens_details": {"reasoning_tokens": 2}}, **extra})


@pytest.fixture
def make(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENROUTER_API_KEY", "clave-de-prueba")

    def _make(*responses, **kw):
        """Cada elemento es una Response, una excepción o una función async(request)."""
        queue, requests = list(responses), []

        async def handler(request):
            requests.append(json.loads(request.content))
            r = queue.pop(0) if len(queue) > 1 else queue[0]
            if isinstance(r, Exception):
                raise r
            return await r(request) if callable(r) else r

        llm = OpenRouterLLM(backoff_base=0.001, telemetry=Telemetry("t", tmp_path / "logs"),
                            **{"cache": None, **kw})
        llm._transport = httpx.MockTransport(handler)
        return llm, requests

    return _make


def statuses(llm):
    return [r.status for r in llm.telemetry.records]


def test_ok_registra_metricas_y_etapa(make):
    llm, _ = make(ok())
    with stage("extraccion"):
        assert llm.complete("x").text == "hola"
    r = llm.telemetry.records[0]
    assert (r.stage, r.prompt_tokens, r.completion_tokens, r.reasoning_tokens) == ("extraccion", 10, 5, 2)
    assert (r.cost_usd, r.provider, r.status, r.prompt) == (0.001, "P", "ok", None)
    assert load_records(llm.telemetry.path).iloc[0]["cost_usd"] == 0.001


@pytest.mark.parametrize("falla", [
    httpx.Response(429, text="rate limit"),
    httpx.Response(503),
    httpx.Response(402, json={"error": {"code": 402, "metadata": {"reason": "in_flight_budget_exhausted"}}}),
    httpx.Response(200, text="   \n  "),  # JSON cortado
    httpx.Response(200, json={"error": {"code": 502, "message": "upstream"}}),
    httpx.ConnectError("sin red"),
    httpx.ReadTimeout("lento"),
])
def test_transitorios_se_reintentan(make, falla):
    llm, _ = make(falla, ok())
    assert llm.complete("x").text == "hola"
    assert statuses(llm) == ["retry", "ok"]
    assert len({r.call_id for r in llm.telemetry.records}) == 1


@pytest.mark.parametrize("code", [400, 401, 402, 404])
def test_definitivos_no_se_reintentan(make, code):
    llm, reqs = make(httpx.Response(code, text="no"))
    with pytest.raises(OpenRouterError):
        llm.complete("x")
    assert len(reqs) == 1 and statuses(llm) == ["error"]


def test_agota_reintentos(make):
    llm, _ = make(httpx.Response(429), max_retries=2)
    with pytest.raises(OpenRouterError):
        llm.complete("x")
    assert statuses(llm) == ["retry", "retry", "error"]


def test_timeout_total(make):
    async def lenta(_):
        await asyncio.sleep(5)
    llm, _ = make(lenta, ok(), timeout=0.05)
    assert llm.complete("x").text == "hola"
    assert llm.telemetry.records[0].cost_usd is None
    assert llm.telemetry.summary().loc["TOTAL", "costo_desconocido"] == 1


def test_respuesta_vacia_suma_su_costo(make):
    llm, _ = make(ok(content=""), ok())
    llm.complete("x")
    assert llm.telemetry.total_cost_usd == pytest.approx(0.002)
    llm, reqs = make(ok(content="", finish="length"))
    with pytest.raises(OpenRouterError):
        llm.complete("x")
    assert len(reqs) == 1


def test_backoff_crece_y_respeta_retry_after():
    assert 1 <= backoff(1, None) <= 2
    assert 8 <= backoff(4, None) <= 9
    assert 20 <= backoff(1, 20) <= 21
    assert backoff(20, None) == 60


def test_etapas_concurrentes_no_se_mezclan(make):
    llm, _ = make(ok())

    async def tarea(nombre):
        with stage(nombre):
            await asyncio.sleep(0)
            await llm.acomplete("x")

    async def main():
        await asyncio.gather(*(tarea(n) for n in ["a", "b"] * 10))

    asyncio.run(main())
    s = llm.telemetry.summary()
    assert (s.loc["a", "llamadas"], s.loc["b", "llamadas"], s.loc["TOTAL", "llamadas"]) == (10, 10, 20)
    assert len(load_records(llm.telemetry.path)) == 20


def test_sync_dentro_de_un_loop_activo_como_jupyter(make):
    llm, _ = make(ok())

    async def celda():
        with stage("notebook"):
            return llm.complete("x").text

    assert asyncio.run(celda()) == "hola"
    assert llm.telemetry.records[0].stage == "notebook"


def test_streaming(make):
    def ev(d):
        return "data: " + json.dumps(d) + "\n\n"
    sse = (": keepalive\n\n" + ev({"id": "g", "choices": [{"delta": {"content": "ho"}}]})
           + ev({"choices": [{"delta": {"content": "la"}, "finish_reason": "stop"}]})
           + ev({"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2, "cost": 0.5}})
           + "data: [DONE]\n\n")
    llm, _ = make(httpx.Response(429), httpx.Response(200, text=sse))

    async def main():
        return [r.delta async for r in await llm.astream_complete("x")]

    assert asyncio.run(main()) == ["ho", "la"]
    assert statuses(llm) == ["retry", "ok"]
    r = llm.telemetry.records[1]
    assert (r.cost_usd, r.finish_reason) == (0.5, "stop") and r.time_to_first_token_s is not None


def test_salida_estructurada_y_clave_fuera_de_la_serializacion(make):
    class Punto(BaseModel):
        x: int

    llm, _ = make(ok(content='{"x": 3}'))
    assert llm.structured_predict(Punto, PromptTemplate("dame un punto")).x == 3
    assert "clave-de-prueba" not in llm.to_json()
    assert "clave-de-prueba" not in llm.telemetry.path.read_text()


def test_proveedor_fijo_y_tope_de_salida(make):
    llm, reqs = make(ok())
    llm.complete("x")
    assert reqs[0]["provider"] == {"only": ["crusoe"]} and reqs[0]["max_tokens"] == 16384
    llm, reqs = make(ok(), provider=None)
    llm.complete("x")
    assert "provider" not in reqs[0]
