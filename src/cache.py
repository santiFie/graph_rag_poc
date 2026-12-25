"""Caché en disco por etapa, direccionada por contenido.

Cada resultado se guarda en `cache/<etapa>/<sha256 de sus entradas>.json`. Si cambia el prompt,
el chunk o un parámetro, cambia el hash y se recalcula solo eso. La invalidación se propaga sola,
porque la salida de una etapa es la entrada de la siguiente.

Alternativa descartada: `IngestionCache` de LlamaIndex calcula un único hash para todos los nodos
juntos (cambia un chunk, se rehacen todos) y no cubre resúmenes ni Map-Reduce.

Uso:
    cache = DiskCache()
    comunidades = cache.get_or_compute("leiden", {"grafo": aristas, "semilla": 42}, calcular)
"""

import hashlib
import json
import logging
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Union

logger = logging.getLogger("graphrag.cache")

CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"


def hash_inputs(inputs: Any) -> str:
    """SHA-256 del JSON canónico (el orden de las claves no importa, el de las listas sí).

    Falla si algo no es serializable, a propósito: convertirlo con `str()` podría incluir una
    dirección de memoria, y la clave cambiaría en cada corrida sin que nadie lo note.
    """
    return hashlib.sha256(_canonical(inputs).encode("utf-8")).hexdigest()


def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def hash_file(path: Union[str, Path]) -> str:
    """Hash de los bytes de un archivo: detecta cambios aunque conserve el nombre."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class DiskCache:
    def __init__(self, root: Union[str, Path] = CACHE_DIR):
        self.root = Path(root)

    def path(self, stage: str, inputs: Any) -> Path:
        folder = re.sub(r"[^\w-]+", "_", stage)  # evita rutas fuera de `root`
        return self.root / folder / f"{hash_inputs(inputs)}.json"

    def get(self, stage: str, inputs: Any) -> Optional[Dict[str, Any]]:
        """Devuelve la entrada completa (`value`, `meta`, `inputs`, `created_at`) o None."""
        path = self.path(stage, inputs)
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except json.JSONDecodeError:
            logger.warning("entrada de caché ilegible, se recalcula: %s", path)
            return None

    def put(self, stage: str, inputs: Any, value: Any, meta: Optional[Dict[str, Any]] = None) -> None:
        path = self.path(stage, inputs)
        path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "stage": stage,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "meta": meta or {},
            "inputs": inputs,  # se guardan para poder abrir el archivo y entender de dónde salió
            "value": value,
        }
        # Escribir aparte y renombrar: un corte nunca deja una entrada a medias.
        tmp = path.with_name(f".{path.stem}.{uuid.uuid4().hex}.tmp")
        try:
            tmp.write_text(json.dumps(entry, ensure_ascii=False, indent=1), encoding="utf-8")
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)

    def get_or_compute(self, stage: str, inputs: Any, compute: Callable[[], Any],
                       refresh: bool = False) -> Any:
        """Devuelve el valor guardado, o lo calcula y lo guarda. Si `compute` falla, no guarda nada.

        El resultado pasa siempre por JSON, así es idéntico la primera vez y las siguientes
        (por ejemplo, una tupla vuelve como lista en ambos casos).
        """
        entry = None if refresh else self.get(stage, inputs)
        if entry is None:
            value = json.loads(json.dumps(compute(), ensure_ascii=False))
            self.put(stage, inputs, value)
            return value
        return entry["value"]

    def stats(self) -> Dict[str, Dict[str, Any]]:
        """Cantidad de entradas y tamaño por etapa."""
        out = {}
        for folder in sorted(p for p in self.root.glob("*") if p.is_dir()):
            files = list(folder.glob("*.json"))
            out[folder.name] = {
                "entradas": len(files),
                "mb": round(sum(f.stat().st_size for f in files) / 1e6, 2),
            }
        return out
