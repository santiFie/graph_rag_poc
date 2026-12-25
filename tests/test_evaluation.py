"""Tests sin red ni Neo4j del evaluador y de la protección del grafo."""

import pytest
from llama_index.core.schema import NodeWithScore, TextNode

from src import evaluation as ev
from src.graph_db import prepare_graph


def test_preguntas_mini_son_un_subconjunto():
    mini, todas = ev.load_questions(mini=True), ev.load_questions()
    assert {q["id"] for q in mini} < {q["id"] for q in todas}
    assert all(q["en_mini"] for q in mini)


def test_evidencia_ignora_guiones_y_espacios_tipograficos():
    texto = "calculator, question\u2011answering, search\u2011engine, translation, calendar"
    assert ev.evidence_found("L2", texto) == "5/5"
    assert ev.evidence_found("L4", "24\u202f% y 47\u202f%") == "2/2"


def test_evidencia_no_confunde_numeros_parecidos():
    assert ev.evidence_found("L4", "124 % y 0.47") == "0/2"


def test_evidencia_vacia_si_no_es_local():
    assert ev.evidence_found("G1", "cualquier cosa") == ""


def test_guardar_y_leer_resultados(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "RESULTS_DIR", tmp_path / "results")
    ev.save_results("prueba", [{"id": "L1"}], {"costo_usd": 0.1})
    assert ev.load_results("prueba")["preguntas"] == [{"id": "L1"}]


def test_contexto_incluye_metadata():
    nodo = NodeWithScore(node=TextNode(text="hola", metadata={"file_name": "ReAct.pdf"}), score=1.0)
    assert "ReAct.pdf" in ev.context_text([nodo]) and "hola" in ev.context_text([nodo])


class FakeStore:
    def __init__(self, total, marks):
        self.total, self.marks, self.deleted = total, marks, False

    def structured_query(self, query, param_map=None):
        if "DELETE" in query:
            self.deleted = True
        elif "count(n)" in query:
            return [{"n": self.total}]
        elif "RETURN m.name" in query:
            return [{"name": m} for m in self.marks]
        else:
            self.marks = [param_map["name"]]
        return []


@pytest.mark.parametrize("marks", [["otro"], []])
def test_no_borra_un_grafo_ajeno(marks):
    store = FakeStore(10, marks)
    with pytest.raises(RuntimeError):
        prepare_graph(store, "mio")
    assert not store.deleted


@pytest.mark.parametrize("total,marks,overwrite", [(0, [], False), (10, ["mio"], False), (10, ["otro"], True)])
def test_reemplaza_cuando_corresponde(total, marks, overwrite):
    store = FakeStore(total, marks)
    prepare_graph(store, "mio", overwrite=overwrite)
    assert store.deleted and store.marks == ["mio"]
