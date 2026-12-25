"""Corre las preguntas de evaluación sobre cualquier query engine y mide lo mismo en todos.

Los baselines y GraphRAG usan esta misma función, así la comparación de la Fase 6 es justa.
"""

import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import tiktoken
from llama_index.core.schema import MetadataMode, NodeWithScore

from .telemetry import Telemetry, stage

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"

# Datos que tienen que aparecer para responder bien cada pregunta local. Buscarlos por separado en
# el contexto y en la respuesta distingue dos fallas: no encontrar el dato, o tenerlo y no usarlo.
EVIDENCE = {
    "L1": ["hotpot", "fever", "alfworld", "webshop"],
    "L2": ["calculator", r"question[\s-]answering|Q&A", "search", "translation", "calendar"],
    "L3": [r"32\.1", r"92\.5"],
    "L4": [r"\b24(\.\d)?\s?\\?%", r"\b47(\.\d)?\s?\\?%"],
    "L5": [r"\b4(\.0)?\s?\\?%", r"\b74\s?\\?%"],
}

_encoder = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(_encoder.encode(text, disallowed_special=()))


def load_questions(mini: bool = False) -> List[Dict[str, Any]]:
    """Preguntas fijas. Con `mini=True`, solo las que se pueden responder con el subset mini."""
    questions = json.loads((ROOT / "eval_questions.json").read_text(encoding="utf-8"))["questions"]
    return [q for q in questions if q["en_mini"] or not mini]


def evidence_found(question_id: str, text: str) -> str:
    """Cuántos de los datos clave aparecen, ej. '2/2'. Vacío si la pregunta no es local."""
    patterns = EVIDENCE.get(question_id)
    if not patterns:
        return ""
    # El LLM usa guiones y espacios tipográficos ("question‑answering", "24 %"): se unifican.
    text = re.sub(r"[\u2010-\u2015]", "-", unicodedata.normalize("NFKC", text))
    return f"{sum(bool(re.search(p, text, re.I)) for p in patterns)}/{len(patterns)}"


def context_text(nodes: List[NodeWithScore]) -> str:
    """El contexto tal como lo recibe el LLM: chunks con su metadata, separados por líneas en blanco."""
    return "\n\n".join(n.node.get_content(metadata_mode=MetadataMode.LLM) for n in nodes)


def run_questions(query_engine: Any, questions: List[Dict[str, Any]], telemetry: Telemetry,
                  stage_name: str) -> List[Dict[str, Any]]:
    """Responde cada pregunta y registra contexto, tokens, costo y latencia.

    Costo y latencia son los de la llamada original aunque la respuesta salga de la caché. La
    latencia suma las llamadas a modelos: no incluye Neo4j ni descuenta las que van en paralelo.
    """
    results = []
    for q in questions:
        first = len(telemetry.records)
        with stage(stage_name):
            response = query_engine.query(q["pregunta"])
        calls = [r for r in telemetry.records[first:] if r.status in {"ok", "cached"}]
        context = context_text(response.source_nodes)
        results.append({
            "id": q["id"],
            "categoria": q["categoria"],
            "pregunta": q["pregunta"],
            "respuesta": str(response),
            "chunks": [n.node.node_id for n in response.source_nodes],
            "documentos": len({n.node.metadata.get("file_name") for n in response.source_nodes}),
            "tokens_contexto": count_tokens(context),
            "dato_en_contexto": evidence_found(q["id"], context),
            "dato_en_respuesta": evidence_found(q["id"], str(response)),
            "llamadas_llm": sum(r.completion_tokens > 0 for r in calls),
            "costo_usd": sum(r.original_cost_usd or 0.0 for r in calls),
            "latencia_s": round(sum(r.latency_s for r in calls), 2),
        })
    return results


def save_results(name: str, results: List[Dict[str, Any]], indexing: Dict[str, float]) -> Path:
    """Guarda los resultados en `results/<name>.json` para compararlos en la Fase 6."""
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{name}.json"
    data = {"sistema": name, "indexacion": indexing, "preguntas": results}
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def load_results(name: str) -> Dict[str, Any]:
    return json.loads((RESULTS_DIR / f"{name}.json").read_text(encoding="utf-8"))


def results_table(results: List[Dict[str, Any]]) -> pd.DataFrame:
    """Vista compacta, sin los textos largos."""
    return pd.DataFrame(results).drop(columns=["pregunta", "respuesta", "chunks"]).set_index("id")
