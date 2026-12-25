"""Utilidades para compartir una única base Neo4j entre experimentos.

Neo4j Community admite una sola base de datos, y acá se guardan varios grafos a lo largo de las
fases (el del baseline, el de GraphRAG). Mezclarlos invalidaría la comparación, así que cada uno
deja una marca con su nombre.
"""

from typing import Any


def prepare_graph(store: Any, name: str, overwrite: bool = False) -> None:
    """Deja la base vacía y marcada para el grafo `name`.

    Si ya contiene ese mismo grafo lo borra, porque se reconstruye desde la caché en segundos. Si
    contiene otro, falla salvo que se pase `overwrite=True`, para no perderlo sin querer.
    """
    total = store.structured_query("MATCH (n) RETURN count(n) AS n")[0]["n"]
    marks = [r["name"] for r in store.structured_query("MATCH (m:GraphMark) RETURN m.name AS name")]
    if total and marks != [name] and not overwrite:
        raise RuntimeError(
            f"Neo4j contiene otro grafo ({marks or 'sin marca'}, {total} nodos). "
            "Para reemplazarlo: prepare_graph(..., overwrite=True)"
        )
    store.structured_query("MATCH (n) CALL (n) { DETACH DELETE n } IN TRANSACTIONS OF 1000 ROWS")
    store.structured_query("CREATE (:GraphMark {name: $name})", param_map={"name": name})
