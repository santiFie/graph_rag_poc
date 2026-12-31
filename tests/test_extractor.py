"""Tests sin red ni costo: un LLM falso devuelve respuestas preparadas."""

import asyncio
import json

import httpx
import pytest
from llama_index.core.graph_stores.types import KG_NODES_KEY, KG_RELATIONS_KEY
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.schema import TextNode

from src.cache import DiskCache
from src.extractor import (
    ExtractionError, Extraction, GraphRAGExtractor, extraction_records, merge_passes, response_format)
from src.openrouter_llm import OpenRouterLLM
from src.telemetry import Telemetry


def ent(name, type="TECHNIQUE", description="d"):
    return {"name": name, "type": type, "description": description}


def rel(source, target, strength=5, description="r"):
    return {"source": source, "target": target, "strength": strength, "description": description}


def out(entities=(), relationships=()):
    return json.dumps({"entities": list(entities), "relationships": list(relationships)})


def parse(*args):
    return Extraction.model_validate_json(out(*args))


def node(id="c1", text="texto"):
    return TextNode(id_=id, text=text, metadata={"file_name": "ReAct.pdf"})


@pytest.fixture
def make(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENROUTER_API_KEY", "clave-de-prueba")

    def _make(reply, **kw):
        """`reply(body)` devuelve el texto, o una tupla (texto, finish_reason)."""
        requests = []

        async def handler(request):
            body = json.loads(request.content)
            requests.append(body)
            r = reply(body)
            text, finish = r if isinstance(r, tuple) else (r, "stop")
            return httpx.Response(200, json={
                "choices": [{"message": {"content": text}, "finish_reason": finish}], "usage": {"cost": 0.001}})

        llm = OpenRouterLLM(telemetry=Telemetry("t", None), cache=DiskCache(tmp_path / "cache"), max_retries=0)
        llm._transport = httpx.MockTransport(handler)
        return GraphRAGExtractor(llm=llm, **kw), requests

    return _make


def sequence(*replies):
    queue = list(replies)
    return lambda body: queue.pop(0)


# ---------------------------------------------------------------- validación y unión

def test_limpia_tipografia_y_acota_strength():
    x = parse([ent(' "GPT\u20114" ')], [rel("GPT\u20114", "ReAct", 12), rel("a", "b", -3)])
    assert x.entities[0].name == "GPT-4"
    assert [r.strength for r in x.relationships] == [10, 1]


def test_une_pasadas_sin_repetir():
    first = parse([ent("ReAct", description="uno")], [rel("ReAct", "ALFWorld", 4, "x")])
    second = parse([ent("REACT", description="dos"), ent("ALFWorld", "BENCHMARK", "env")],
                   [rel("react", "alfworld", 9, "y")])
    m = merge_passes("c", [first, second])
    react, alf = m.entities
    assert (react["name"], react["description"], react["gleaning"]) == ("ReAct", "uno dos", 0)
    # ALFWorld se conocía solo por la relación; el gleaning completó sus datos.
    assert (alf["type"], alf["description"], alf["inferred"]) == ("BENCHMARK", "env", False)
    (r,) = m.relationships
    assert (r["source"], r["target"], r["strength"], r["description"]) == ("ReAct", "ALFWorld", 9, "x y")


def test_sin_aristas_colgantes_ni_bucles():
    m = merge_passes("c", [parse([ent("A", "INVENTADO")], [rel("A", "B"), rel("A", "a"), rel("A", "")])])
    assert [(e["name"], e["type"], e["inferred"]) for e in m.entities] == [("A", "OTHER", False), ("B", "OTHER", True)]
    assert len(m.relationships) == 1


def test_esquema_estricto():
    schema = response_format(["MODEL", "OTHER"])["json_schema"]["schema"]
    for obj in [schema, *schema["$defs"].values()]:
        assert obj["additionalProperties"] is False
        assert set(obj["required"]) == set(obj["properties"])
    assert schema["$defs"]["ExtractedEntity"]["properties"]["type"]["enum"] == ["MODEL", "OTHER"]


# ---------------------------------------------------------------- llamadas al LLM

def test_gleaning_es_una_conversacion_y_se_mide_aparte(make):
    first = out([ent("A")])
    extractor, requests = make(sequence(first, out([ent("B")])), max_gleanings=1)
    result = extractor([node()])[0]
    assert [e.name for e in result.metadata[KG_NODES_KEY]] == ["A", "B"]
    assert [e.properties["gleaning"] for e in result.metadata[KG_NODES_KEY]] == [0, 1]
    assert [m["role"] for m in requests[1]["messages"]] == ["user", "assistant", "user"]
    assert requests[1]["messages"][1]["content"] == first
    assert requests[0]["response_format"]["type"] == "json_schema"
    assert [r.stage for r in extractor.llm.telemetry.records] == ["extraccion", "extraccion_gleaning"]


def test_gleaning_vacio_corta(make):
    extractor, requests = make(sequence(out([ent("A")]), out()), max_gleanings=3)
    extractor([node()])
    assert len(requests) == 2


def test_agregar_gleaning_reutiliza_la_primera_pasada(make):
    extractor, requests = make(sequence(out([ent("A")]), out([ent("B")])), max_gleanings=0)
    extractor([node()])
    extractor.max_gleanings = 1
    extractor([node()])
    assert len(requests) == 2


@pytest.mark.parametrize("mala, roles", [
    ('{"entities": []}', ["user", "assistant", "user"]),  # inválida: se le muestra su error
    (('{"entities": [', "length"), ["user", "user"]),  # truncada: se le pide menos
    (("", "length"), ["user", "user"]),  # gastó todo razonando
])
def test_respuesta_mala_se_vuelve_a_pedir(make, mala, roles):
    extractor, requests = make(sequence(mala, out([ent("A")])), max_gleanings=0)
    assert extractor([node()])[0].metadata[KG_NODES_KEY][0].name == "A"
    assert [m["role"] for m in requests[1]["messages"]] == roles


def test_un_chunk_fallido_avisa_sin_perder_el_resto(make):
    extractor, requests = make(lambda b: "no es json" if "MALO" in b["messages"][0]["content"] else out([ent("A")]),
                               max_gleanings=0, max_attempts=2)
    with pytest.raises(ExtractionError, match="1 de 3 chunks.*malo"):
        extractor([node("a", "uno"), node("malo", "MALO"), node("b", "dos")])
    before = len(requests)
    extractor([node("a", "uno"), node("b", "dos")])
    assert len(requests) == before  # salieron de la caché


# ---------------------------------------------------------------- contrato con LlamaIndex

def test_propiedades_y_no_modifica_la_entrada(make):
    extractor, requests = make(lambda b: out([ent('El "A"'), ent("B")], [rel('El "A"', "B", 7, "usa")]), max_gleanings=0)
    original = node()
    result = extractor([original])[0]
    assert KG_NODES_KEY not in original.metadata
    r = result.metadata[KG_RELATIONS_KEY][0]
    assert (r.label, r.properties["strength"], r.properties["relationship_description"]) == ("RELATED_TO", 7, "usa")
    assert r.properties["source_chunk_id"] == "c1"
    assert {r.source_id, r.target_id} == {e.id for e in result.metadata[KG_NODES_KEY]}
    assert "ReAct.pdf" not in requests[0]["messages"][0]["content"]
    json.dumps(extraction_records([result]))


def test_funciona_en_ingestion_pipeline_y_dentro_de_un_event_loop(make):
    extractor, _ = make(lambda b: out([ent("A")]), max_gleanings=0)
    assert IngestionPipeline(transformations=[extractor]).run(nodes=[node()])[0].metadata[KG_NODES_KEY]

    async def como_jupyter():
        return extractor([node()])

    assert asyncio.run(como_jupyter())[0].metadata[KG_NODES_KEY]


@pytest.mark.parametrize("crudo, limpio", [("**ReAct**", "ReAct"), ("“ReAct”", "ReAct"), ('campo "x"', 'campo "x"')])
def test_quita_solo_comillas_que_envuelven(crudo, limpio):
    assert parse([ent(crudo)]).entities[0].name == limpio
