import json

import httpx
import pytest

from src import ingestion
from src.cache import DiskCache, hash_inputs
from src.embeddings import OpenRouterEmbedding
from src.telemetry import Telemetry, stage
from tests.test_openrouter_llm import make, ok, statuses  # noqa: F401


@pytest.fixture
def cache(tmp_path):
    return DiskCache(tmp_path / "cache")


def test_clave_depende_del_contenido():
    assert hash_inputs({"a": 1, "b": 2}) == hash_inputs({"b": 2, "a": 1})
    assert hash_inputs({"a": [1, 2]}) != hash_inputs({"a": [2, 1]})
    with pytest.raises(TypeError):
        hash_inputs({"a": object()})


def test_get_or_compute(cache):
    calls = []
    def compute():
        calls.append(1)
        return ("ñ", len(calls))
    assert cache.get_or_compute("e", {"x": 1}, compute) == ["ñ", 1]
    assert cache.get_or_compute("e", {"x": 1}, compute) == ["ñ", 1]
    assert cache.get_or_compute("e", {"x": 1}, compute, refresh=True) == ["ñ", 2]
    assert cache.get_or_compute("e", {"x": 2}, compute) == ["ñ", 3]
    assert cache.stats()["e"]["entradas"] == 2


def test_error_no_se_guarda_y_archivo_corrupto_se_recalcula(cache):
    with pytest.raises(ZeroDivisionError):
        cache.get_or_compute("e", 1, lambda: 1 / 0)
    assert cache.get("e", 1) is None
    cache.put("e", 1, "bien")
    cache.path("e", 1).write_text('{"value": "cort')
    assert cache.get_or_compute("e", 1, lambda: "nuevo") == "nuevo"
    assert [p.suffix for p in (cache.root / "e").iterdir()] == [".json"]


def test_etapa_no_escapa_de_la_carpeta(cache):
    assert cache.root in cache.path("../../afuera", 1).resolve().parents


def test_llm_segunda_llamada_no_usa_la_red(make, cache):
    llm, reqs = make(ok(), cache=cache)
    with stage("extraccion"):
        a, b = llm.complete("x"), llm.complete("x")
    assert (a.text, a.raw) == (b.text, b.raw) and len(reqs) == 1
    assert statuses(llm) == ["ok", "cached"]
    r = llm.telemetry.records[1]
    assert (r.cost_usd, r.original_cost_usd, r.prompt_tokens) == (0.0, 0.001, 10)
    s = llm.telemetry.summary().loc["extraccion"]
    assert (s["llamadas"], s["cacheadas"], s["intentos"]) == (2, 1, 1)
    assert s["costo_usd"] == pytest.approx(0.001) and s["costo_sin_cache_usd"] == pytest.approx(0.002)


def test_llm_cualquier_cambio_invalida(make, cache):
    llm, reqs = make(ok(), cache=cache)
    llm.complete("x")
    llm.complete("y")
    llm.complete("x", temperature=0.5)
    llm.sample = 1
    llm.complete("x")
    llm.sample, llm.refresh = 0, True
    llm.complete("x")
    assert len(reqs) == 5


def test_llm_no_guarda_truncadas(make, cache):
    llm, reqs = make(ok(finish="length"), cache=cache)
    llm.complete("x")
    llm.complete("x")
    assert len(reqs) == 2


def test_cache_no_contiene_la_clave(make, cache):
    llm, _ = make(ok(), cache=cache)
    llm.complete("x")
    assert "clave-de-prueba" not in next(cache.root.rglob("*.json")).read_text()


def test_embeddings_solo_pide_los_que_faltan(cache, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "clave-de-prueba")
    pedidos, fallas = [], [httpx.Response(429)]

    def handler(request):
        if fallas:
            return fallas.pop()
        texts = json.loads(request.content)["input"]
        pedidos.append(texts)
        # Desordenados a propósito: hay que respetar `index`.
        data = [{"index": i, "embedding": [float(len(t))]} for i, t in enumerate(texts)][::-1]
        return httpx.Response(200, json={"data": data, "usage": {"prompt_tokens": 9, "cost": 0.3}})

    emb = OpenRouterEmbedding(cache=cache, backoff_base=0.001, telemetry=Telemetry(logs_dir=None))
    emb._transport = httpx.MockTransport(handler)
    assert emb.get_text_embedding_batch(["a", "bb"]) == [[1.0], [2.0]]
    assert emb.get_text_embedding_batch(["ccc", "a", "ccc"]) == [[3.0], [1.0], [3.0]]
    assert emb.get_query_embedding("bb") == [2.0]
    assert pedidos == [["a", "bb"], ["ccc"]]
    assert statuses(emb) == ["retry", "ok", "cached", "ok", "cached"]
    total = emb.telemetry.summary().loc["TOTAL"]
    assert total["costo_usd"] == pytest.approx(0.6)
    assert total["costo_sin_cache_usd"] == pytest.approx(0.9)  # "a" (0,1) y "bb" (0,2) reutilizados


@pytest.mark.parametrize("encabezado", [
    "## Appendix", "## 8 Appendix", "## A Appendix", "## A Additional Results", "## **A.1 Details**",
    "## 6. Appendix", "## A. Prompts"])
def test_recorte_conserva_el_apendice(encabezado):
    text = f"# T\n\nLas references importan.\n\n## **References**\n\nA. Autor, 2020.\n\n## Checklist\n\nsí\n\n{encabezado}\n\nutil"
    kept, removed = ingestion.strip_references(text)
    assert "Las references importan" in kept and kept.endswith(f"{encabezado}\n\nutil")
    assert "Autor" not in kept and "Checklist" not in kept and "Autor" in removed


def test_recorte_sin_apendice_o_sin_referencias():
    assert ingestion.strip_references("cuerpo\n\n## 7. REFERENCES\n\ncita")[0].strip() == "cuerpo"
    assert ingestion.strip_references("## Agents\n\nsin citas") == ("## Agents\n\nsin citas", "")


def test_chunks_estables_y_parametros_en_la_clave(cache):
    pages = ["Una oración sobre agentes. " * 200, "Otra página. " * 100]
    a = ingestion.chunk_document("Doc.pdf", pages, 100, 10, cache)
    b = ingestion.chunk_document("Doc.pdf", pages, 100, 10, cache)
    assert a[0].id_ == "Doc-100-10-0000" and [n.to_dict() for n in a] == [n.to_dict() for n in b]
    assert len(ingestion.chunk_document("Doc.pdf", pages, 200, 10, cache)) < len(a)
    assert cache.stats()["chunks"]["entradas"] == 2
    assert "README.md" not in [p.name for p in ingestion.corpus_files()]
