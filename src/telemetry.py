"""Telemetría de llamadas al LLM: costo, tokens, latencia, reintentos y errores.

Por qué existe: GraphRAG llama al LLM en muchas etapas (extracción, gleanings, resúmenes,
Map-Reduce). Para responder en la Fase 6 "¿cuánto más caro y lento es que un RAG vectorial?"
hay que saber qué etapa gastó qué. Un total global no alcanza.

Se guarda **una fila por intento HTTP** (no por llamada lógica): si una llamada necesitó tres
intentos, se ven los tres. Las filas de una misma llamada comparten `call_id`.

Uso:
    telemetry = Telemetry(run_name="baselines")
    with stage("extraccion"):
        llm.complete("...")
    telemetry.summary()            # DataFrame por etapa
    telemetry.summary(by="model")
"""

import json
import logging
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, List, Optional, Union

import pandas as pd

LOGS_DIR = Path(__file__).resolve().parent.parent / "logs"
NO_STAGE = "sin_etapa"

# ContextVar en vez de variable global: cada tarea asyncio hereda la etapa desde donde fue
# creada, así dos etapas concurrentes no se pisan.
_stage: ContextVar[str] = ContextVar("llm_stage", default=NO_STAGE)


@contextmanager
def stage(name: str) -> Iterator[None]:
    """Atribuye a la etapa `name` las llamadas al LLM hechas dentro del bloque."""
    token = _stage.set(name)
    try:
        yield
    finally:
        _stage.reset(token)


def current_stage() -> str:
    return _stage.get()


@dataclass
class LLMCallRecord:
    """Un intento HTTP contra OpenRouter."""

    call_id: str
    attempt: int  # 1 = primer intento
    stage: str
    model: str  # modelo pedido
    # "ok" | "cached" (salió de la caché) | "retry" (falló y se reintentó) | "error" (definitiva)
    status: str
    # En "cached", la latencia y los tokens son los de la llamada original: si no, en la Fase 6
    # una consulta cacheada parecería instantánea y gratuita.
    latency_s: float
    timestamp: str = ""
    model_used: Optional[str] = None  # modelo que respondió realmente
    provider: Optional[str] = None  # proveedor al que ruteó OpenRouter
    generation_id: Optional[str] = None  # para buscar la llamada en el panel de OpenRouter
    finish_reason: Optional[str] = None
    http_status: Optional[int] = None
    error: Optional[str] = None
    prompt_tokens: int = 0
    completion_tokens: int = 0  # incluye reasoning_tokens
    reasoning_tokens: int = 0
    cached_tokens: int = 0
    # None = costo desconocido, que NO es lo mismo que gratis. Ej.: un timeout nuestro puede
    # haber sido facturado igual por el proveedor.
    cost_usd: Optional[float] = None  # lo pagado en esta corrida: 0 si salió de la caché
    original_cost_usd: Optional[float] = None  # lo que costó cuando se generó
    time_to_first_token_s: Optional[float] = None  # solo en streaming
    prompt: Optional[str] = None  # solo con log_content=True
    response: Optional[str] = None


class Telemetry:
    """Acumula registros en memoria y los agrega a `logs/<run>.jsonl`."""

    def __init__(self, run_name: str = "run", logs_dir: Optional[Union[str, Path]] = LOGS_DIR):
        """`logs_dir=None` desactiva la escritura a disco."""
        self.records: List[LLMCallRecord] = []
        self._lock = threading.Lock()
        self.path: Optional[Path] = None
        if logs_dir is not None:
            ts = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            self.path = Path(logs_dir) / f"{run_name}-{ts}.jsonl"

    def record(self, rec: LLMCallRecord) -> None:
        rec.timestamp = rec.timestamp or datetime.now(timezone.utc).isoformat()
        with self._lock:
            self.records.append(rec)
            if self.path:
                # Se escribe en cada llamada: si el notebook se corta, no se pierde lo gastado.
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")

    @property
    def total_cost_usd(self) -> float:
        return sum(r.cost_usd or 0.0 for r in self.records)

    def to_dataframe(self) -> pd.DataFrame:
        columns = list(LLMCallRecord.__dataclass_fields__)
        return pd.DataFrame([asdict(r) for r in self.records], columns=columns)

    def summary(self, by: str = "stage") -> pd.DataFrame:
        return summarize(self.to_dataframe(), by=by)


def load_records(path: Union[str, Path]) -> pd.DataFrame:
    """Lee un `.jsonl` de una corrida anterior."""
    return pd.read_json(path, lines=True)


def summarize(df: pd.DataFrame, by: str = "stage") -> pd.DataFrame:
    """Agrega por `by` (stage, model, provider...) y suma una fila TOTAL.

    - Tokens y costo suman todos los intentos, porque un intento descartado también se paga.
    - `costo_usd` es lo pagado ahora; `costo_sin_cache_usd`, lo que costaría sin caché. Para
      comparar arquitecturas hay que usar el segundo.
    - La latencia usa solo intentos exitosos: mide al modelo, no a los errores ni a las esperas.
    - `costo_desconocido`: intentos sin costo informado. Si es > 0, `costo_usd` es una cota inferior.
    """

    def agg(g: pd.DataFrame) -> dict:
        ok = g[g["status"].isin(["ok", "cached"])]
        return {
            "llamadas": g["call_id"].nunique(),
            "cacheadas": int((g["status"] == "cached").sum()),
            "intentos": int((g["status"] != "cached").sum()),
            "reintentos": int((g["status"] == "retry").sum()),
            "fallidas": int((g["status"] == "error").sum()),
            "tokens_in": int(g["prompt_tokens"].sum()),
            "tokens_out": int(g["completion_tokens"].sum()),
            "tokens_razonamiento": int(g["reasoning_tokens"].sum()),
            "tokens_cacheados": int(g["cached_tokens"].sum()),
            "costo_usd": float(pd.to_numeric(g["cost_usd"]).sum()),
            "costo_sin_cache_usd": float(pd.to_numeric(g["original_cost_usd"]).sum()),
            "costo_desconocido": int(g["cost_usd"].isna().sum()),
            "latencia_p50_s": ok["latency_s"].median(),
            "latencia_p95_s": ok["latency_s"].quantile(0.95),
        }

    if df.empty:
        return pd.DataFrame()
    rows = {str(k): agg(g) for k, g in df.groupby(by, sort=False, dropna=False)}
    rows["TOTAL"] = agg(df)
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = by
    return out


def setup_logging(level: int = logging.INFO) -> None:
    """Muestra en el notebook una línea por llamada, sin activar el DEBUG de otras librerías."""
    logger = logging.getLogger("graphrag")
    logger.setLevel(level)
    logger.propagate = False
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
        logger.addHandler(handler)
