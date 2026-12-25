"""Prueba real de la caché con un documento. Correrla dos veces: la segunda no debe llamar a nada.

    .venv/bin/python scripts/check_cache.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.cache import DiskCache
from src.embeddings import OpenRouterEmbedding
from src.ingestion import DATA_DIR, chunk_document, parse_document
from src.openrouter_llm import OpenRouterLLM
from src.telemetry import Telemetry, stage

PROMPT = "List every entity and relation in this text as 'name | type | one-sentence description':\n"


def timed(name, fn):
    t = time.perf_counter()
    result = fn()
    print(f"{name:12} {time.perf_counter() - t:7.2f}s")
    return result


pages = timed("parseo", lambda: parse_document(DATA_DIR / "Toolformer.pdf"))
nodes = timed("chunks", lambda: chunk_document("Toolformer.pdf", pages))
print(f"             {len(pages)} bloques -> {len(nodes)} chunks, IDs {nodes[0].id_} ... {nodes[-1].id_}")

llm = OpenRouterLLM(telemetry=Telemetry("check-cache"))


def extract():
    with stage("prueba_cache"):
        return [llm.complete(PROMPT + n.text).text for n in nodes[:3]]


timed("llm", extract)
embed = OpenRouterEmbedding(telemetry=llm.telemetry)
with stage("indexar_embeddings"):
    vectors = timed("embeddings", lambda: embed.get_text_embedding_batch([n.text for n in nodes]))
print(f"             {len(vectors)} vectores de {len(vectors[0])}")

columns = ["llamadas", "cacheadas", "intentos", "costo_usd", "costo_sin_cache_usd", "latencia_p50_s"]
print(llm.telemetry.summary()[columns].to_string())
print(DiskCache().stats())
