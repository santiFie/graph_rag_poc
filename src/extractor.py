"""Extracción rica de entidades y relaciones: chunk -> *element instances* (sección 3.1.2 del paper).

Qué agrega frente al `SimpleLLMPathExtractor` que `PropertyGraphIndex` usa por defecto:

- Cada entidad trae tipo y descripción, y cada relación trae descripción y peso (`strength`). Los
  resúmenes de comunidades (Fase 4) se escriben leyendo el grafo y no los documentos: con tripletas
  sueltas no habría qué resumir. El peso es lo que Leiden usa para agrupar.
- *Gleanings*: una segunda pasada sobre el mismo chunk para rescatar lo omitido.
- La salida es JSON con un esquema que el proveedor hace cumplir (`structured_outputs`), en lugar
  de texto que hay que interpretar y del que se pierden líneas sin aviso.

El esquema es **guiado**: los tipos de entidad salen de una lista con `OTHER` como escape, y las
relaciones se describen en prosa libre. Un esquema cerrado perdería lo que no se previó, y uno
totalmente abierto inventa cientos de tipos (842 tipos de relación en el baseline).

Acá no se escribe en Neo4j ni se unen menciones de distintos chunks: eso es la Fase 3.

Uso:
    extractor = GraphRAGExtractor(llm=llm, max_gleanings=1)
    nodes = extractor(load_chunks(mini=True))   # resultado en node.metadata[KG_NODES_KEY / KG_RELATIONS_KEY]
"""

import asyncio
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple, Union

from llama_index.core.base.llms.types import ChatMessage, MessageRole
from llama_index.core.bridge.pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from llama_index.core.graph_stores.types import KG_NODES_KEY, KG_RELATIONS_KEY, EntityNode, Relation
from llama_index.core.schema import BaseNode, MetadataMode, TransformComponent

from .openrouter_llm import OpenRouterError, OpenRouterLLM, _run_sync
from .telemetry import stage

logger = logging.getLogger("graphrag.extractor")

# El paper recomienda adaptar los tipos al dominio (*domain tailoring*); los suyos son de noticias.
ENTITY_TYPES = {
    "MODEL": "a specific language model or model family",
    "AGENT_FRAMEWORK": "a named agent, system or framework built around a model",
    "TECHNIQUE": "a method, prompting strategy, algorithm or training procedure",
    "MEMORY_MECHANISM": "a component or strategy for storing and retrieving information",
    "BENCHMARK": "a dataset, benchmark, environment or evaluation task",
    "METRIC": "a named evaluation measure (never a numeric value)",
    "TOOL_OR_API": "an external tool, API or service that a model can call",
    "PROBLEM_OR_RISK": "a limitation, failure mode, attack or risk",
    "CONCEPT": "another technical idea that is central to the text",
    "OTHER": "relevant, but none of the above",
}
FALLBACK_TYPE = "OTHER"
# Un solo tipo de arista en Neo4j: el significado está en `relationship_description`.
RELATION_LABEL = "RELATED_TO"

# En inglés porque el corpus está en inglés: evita que el modelo traduzca nombres y descripciones.
# El ejemplo es inventado: si alguno de sus nombres aparece en el grafo, es que se filtró del prompt.
EXTRACT_PROMPT = """\
You build a knowledge graph from technical documents about LLM agents. Extract the entities that \
matter in the text below, and the relationships between them. The graph will later be summarized \
WITHOUT access to the text, so descriptions must be specific and self-contained.

For each entity:
- name: as written in the text, singular, without articles. Prefer the short established name ("GPT-4").
- type: one of
{entity_types}
- description: what the text says about it, including concrete findings and numbers.

For each relationship between two extracted entities that the text clearly states or implies:
- source, target: exactly as in the entity names.
- description: how and why they are related. Put results, percentages and conditions here.
- strength: integer from 1 to 10, relative to the other relationships in this text. Use the whole \
scale: 9-10 only for the one to three central claims; 6-8 for relationships the text explains; 3-5 \
for secondary details and single results from a table; 1-2 for passing mentions.

Rules:
- Use only what the text says. Do not add outside knowledge.
- Never extract as entities: numbers, dates, table, figure or section references, file names, \
cited authors, pronouns or generic phrases ("our method", "the authors", "results"). Resolve \
"we" or "our approach" to the system's name when it can be identified.
- If the text contains a sample prompt, question, log or trajectory, the things it talks about \
(household objects, products, people, places, songs, claims to verify) are NOT entities, and \
neither are the literal fields of its format. Extract only what it shows about the technique or system.
- In tables, relate each method to the benchmark or attack being measured, at most once per pair, \
with all its figures in one description. Never create one relationship per cell or per metric.
- Every entity should take part in at least one relationship when the text supports it.
- If there is nothing relevant, return empty lists.

EXAMPLE
Document: PlanWeaver
Text: PlanWeaver splits a goal into subgoals before acting. On KitchenSim it solves 61% of tasks, \
against 48% for direct prompting, although it often repeats failed steps.
Output:
{example}

NOW THE REAL INPUT
Document: {document}
Text:
{text}"""

EXAMPLE = {
    "entities": [
        {"name": "PlanWeaver", "type": "AGENT_FRAMEWORK",
         "description": "PlanWeaver is an agent that splits a goal into subgoals before acting. It solves 61% of KitchenSim tasks but often repeats failed steps."},
        {"name": "KitchenSim", "type": "BENCHMARK",
         "description": "KitchenSim is a task benchmark on which PlanWeaver and direct prompting are compared."},
        {"name": "direct prompting", "type": "TECHNIQUE",
         "description": "Direct prompting is the baseline without subgoal decomposition; it solves 48% of KitchenSim tasks."},
        {"name": "repeated failed steps", "type": "PROBLEM_OR_RISK",
         "description": "Failure mode in which an agent retries steps that already failed."},
    ],
    "relationships": [
        {"source": "PlanWeaver", "target": "KitchenSim", "strength": 9,
         "description": "PlanWeaver solves 61% of the tasks in KitchenSim."},
        {"source": "PlanWeaver", "target": "direct prompting", "strength": 8,
         "description": "PlanWeaver outperforms direct prompting on KitchenSim, 61% against 48%."},
        {"source": "PlanWeaver", "target": "repeated failed steps", "strength": 6,
         "description": "PlanWeaver often repeats steps that already failed."},
    ],
}

# El paper afirma "MANY entities were missed" para presionar al modelo. Acá se le permite contestar
# que no falta nada: así inventa menos, y una respuesta vacía sirve para cortar el ciclo.
GLEANING_PROMPT = """\
Some relevant entities or relationships may have been missed in the previous extraction. Read the \
text again and return ONLY the missing ones, following the same rules and format. Pay attention to \
the middle of the text, and to entities that were left without relationships. New relationships may \
use entities already extracted. Contents of examples are still not entities. If nothing relevant is missing, return empty lists: do not repeat \
items or add trivial ones."""


# ---------------------------------------------------------------------- esquema de la respuesta

# El modelo escribe guiones y espacios tipográficos: "GPT‑4" y "GPT-4" se ven igual, pero en el
# baseline quedaron como dos entidades distintas.
_DASHES = re.compile("[\u2010\u2011\u2012\u2212]")
_WRAPPED = re.compile(r"""^["'`*“‘]+([^"'`*“”‘’]+)["'`*”’]+$""")
_SPACES = re.compile(r"[\s\u200b\u2060\ufeff]+")


def clean_text(text: str) -> str:
    return _SPACES.sub(" ", _DASHES.sub("-", text)).strip()


def clean_name(name: str) -> str:
    name = clean_text(name)
    wrapped = _WRAPPED.match(name)  # solo si lo envuelven por completo: 'campo "x"' queda igual
    return wrapped.group(1).strip() if wrapped else name


class ExtractedEntity(BaseModel):
    model_config = ConfigDict(extra="forbid")  # `structured_outputs` lo exige (additionalProperties)
    name: str
    type: str
    description: str

    _name = field_validator("name")(clean_name)
    _description = field_validator("description")(clean_text)


class ExtractedRelationship(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source: str
    target: str
    description: str
    strength: int

    _names = field_validator("source", "target")(clean_name)
    _description = field_validator("description")(clean_text)

    @field_validator("strength")
    @classmethod
    def _clamp(cls, value: int) -> int:
        # Un 12 no invalida la relación: se acota. No todos los proveedores respetan min/max.
        return min(max(value, 1), 10)


class Extraction(BaseModel):
    """Lo que devuelve el LLM en una pasada."""

    model_config = ConfigDict(extra="forbid")
    entities: List[ExtractedEntity]
    relationships: List[ExtractedRelationship]


def response_format(entity_types: Sequence[str]) -> Dict[str, Any]:
    """`response_format` de OpenRouter. El tipo va como `enum`: el modelo no puede inventar otro."""
    schema = Extraction.model_json_schema()
    schema["$defs"]["ExtractedEntity"]["properties"]["type"]["enum"] = list(entity_types)
    return {"type": "json_schema", "json_schema": {"name": "extraction", "strict": True, "schema": schema}}


# ---------------------------------------------------------------------- unión de las pasadas

@dataclass
class ChunkExtraction:
    """Resultado de un chunk. Conserva las pasadas crudas para poder ver qué aportó cada una."""

    chunk_id: str
    passes: List[Extraction] = field(default_factory=list)  # [primera, gleaning 1, ...]
    entities: List[Dict[str, Any]] = field(default_factory=list)
    relationships: List[Dict[str, Any]] = field(default_factory=list)


def _join(old: str, new: str) -> str:
    return old if new.casefold() in old.casefold() else f"{old} {new}".strip()


def merge_passes(chunk_id: str, passes: List[Extraction],
                 entity_types: Sequence[str] = tuple(ENTITY_TYPES)) -> ChunkExtraction:
    """Une las pasadas de un mismo chunk, sin repetidos y sin aristas colgantes.

    - Los nombres se comparan sin distinguir mayúsculas y queda la primera forma vista. Unir entre
      chunks distintos es *entity resolution* (Fase 3).
    - Si algo se repite, se juntan las descripciones y se toma el `strength` **máximo**. No se suma:
      que el modelo repita una relación del mismo texto no es evidencia nueva.
    - Si una relación nombra una entidad que no se extrajo, se la crea con `inferred=True`. Descartar
      la relación perdería información, y dejarla así apuntaría a un nodo inexistente.
    - `gleaning` indica en qué pasada apareció cada elemento (0 = la primera).
    """
    entities: Dict[str, Dict[str, Any]] = {}
    relationships: Dict[Tuple[str, str], Dict[str, Any]] = {}

    for i, extraction in enumerate(passes):
        for e in extraction.entities:
            if not e.name:
                continue
            kind = e.type if e.type in entity_types else FALLBACK_TYPE
            known = entities.get(e.name.casefold())
            if known is None:
                entities[e.name.casefold()] = {
                    "name": e.name, "type": kind, "description": e.description,
                    "gleaning": i, "inferred": False}
            else:
                known["description"] = _join(known["description"], e.description)
                if known["inferred"]:  # solo se conocía por una relación: ahora tiene datos propios
                    known.update(type=kind, inferred=False)

        for r in extraction.relationships:
            key = (r.source.casefold(), r.target.casefold())
            if not all(key) or key[0] == key[1]:
                continue
            for name in (r.source, r.target):
                entities.setdefault(name.casefold(), {
                    "name": name, "type": FALLBACK_TYPE, "description": "", "gleaning": i, "inferred": True})
            known = relationships.get(key)
            if known is None:
                relationships[key] = {
                    "source": entities[key[0]]["name"], "target": entities[key[1]]["name"],
                    "description": r.description, "strength": r.strength, "gleaning": i}
            else:
                known["description"] = _join(known["description"], r.description)
                known["strength"] = max(known["strength"], r.strength)

    return ChunkExtraction(chunk_id, passes, list(entities.values()), list(relationships.values()))


# ---------------------------------------------------------------------- componente de LlamaIndex

class ExtractionError(RuntimeError):
    """Uno o más chunks no se pudieron extraer."""


class GraphRAGExtractor(TransformComponent):
    """Se usa en `IngestionPipeline(transformations=[...])` o en `PropertyGraphIndex(kg_extractors=[...])`.

    La telemetría separa la primera pasada (etapa `stage_name`) de los gleanings
    (`<stage_name>_gleaning`), para saber cuánto cuesta cada cosa. Como la caché va por etapa, correr
    con `max_gleanings=0` y después con `1` reutiliza la misma primera pasada: la única diferencia
    entre ambos es el gleaning, y no el azar del modelo.
    """

    llm: OpenRouterLLM
    max_gleanings: int = Field(default=1, ge=0, description="Pasadas extra por chunk.")
    entity_types: Dict[str, str] = Field(default_factory=lambda: dict(ENTITY_TYPES))
    # Cada llamada en curso reserva crédito por su salida máxima: un número muy alto puede dar 402.
    num_workers: int = Field(default=10, ge=1, description="Chunks en paralelo.")
    max_attempts: int = Field(default=3, ge=1, description="Intentos por pasada si la respuesta no es válida.")
    stage_name: str = "extraccion"

    @classmethod
    def class_name(cls) -> str:
        return "GraphRAGExtractor"

    def build_prompt(self, node: BaseNode) -> str:
        # Sin metadata: en el baseline el nombre del archivo terminó como entidad ("Injecagent.pdf").
        # El título va aparte porque ayuda a resolver "we" y "our approach".
        return EXTRACT_PROMPT.format(
            entity_types="\n".join(f"  - {k}: {v}" for k, v in self.entity_types.items()),
            example=json.dumps(EXAMPLE, ensure_ascii=False),
            document=Path(node.metadata.get("file_name", "unknown")).stem,
            text=node.get_content(metadata_mode=MetadataMode.NONE),
        )

    async def _ask(self, messages: List[ChatMessage]) -> Tuple[Extraction, str]:
        """Una pasada validada. Si la respuesta no sirve, se vuelve a pedir explicando el problema.

        Explicarlo también cambia el pedido, y con él la clave de caché: repetirlo igual devolvería
        la misma respuesta inválida guardada.
        """
        fmt = response_format(list(self.entity_types))
        extra: List[ChatMessage] = []
        problem = ""
        for _ in range(self.max_attempts):
            try:
                response = await self.llm.achat(messages + extra, response_format=fmt)
                truncated = response.raw["choices"][0].get("finish_reason") == "length"
            except OpenRouterError as e:
                # Gastó toda la salida razonando. Los demás errores ya los reintentó el LLM.
                if "finish_reason=length" not in str(e):
                    raise
                truncated = True
            if truncated:
                # No se le reenvía la respuesta cortada: suele ser una lista repetitiva muy larga.
                problem = "respuesta truncada"
                extra = [ChatMessage(role=MessageRole.USER, content=(
                    "Be concise: return at most the 25 most important entities and 25 relationships."))]
            else:
                text = response.message.content or ""
                try:
                    return Extraction.model_validate_json(text), text
                except ValidationError as e:
                    problem = str(e)[:500]
                    extra = [ChatMessage(role=MessageRole.ASSISTANT, content=text),
                             ChatMessage(role=MessageRole.USER, content=(
                                 f"That output is invalid:\n{problem}\nReturn the full corrected JSON."))]
            logger.warning("extracción inválida, se vuelve a pedir: %s", problem[:200])
        raise ExtractionError(f"sin respuesta válida en {self.max_attempts} intentos: {problem}")

    async def extract_chunk(self, node: BaseNode) -> ChunkExtraction:
        """Primera pasada + gleanings, como una conversación: el modelo ve lo que ya extrajo."""
        messages = [ChatMessage(role=MessageRole.USER, content=self.build_prompt(node))]
        with stage(self.stage_name):
            extraction, text = await self._ask(messages)
        passes = [extraction]
        for _ in range(self.max_gleanings):
            messages += [ChatMessage(role=MessageRole.ASSISTANT, content=text),
                         ChatMessage(role=MessageRole.USER, content=GLEANING_PROMPT)]
            with stage(f"{self.stage_name}_gleaning"):
                extraction, text = await self._ask(messages)
            passes.append(extraction)
            if not extraction.entities and not extraction.relationships:
                break  # el modelo dice que no falta nada
        return merge_passes(node.node_id, passes, list(self.entity_types))

    async def acall(self, nodes: Sequence[BaseNode], **kwargs: Any) -> List[BaseNode]:
        """Devuelve copias de los nodos: volver a correr la celda no acumula resultados repetidos."""
        semaphore = asyncio.Semaphore(self.num_workers)

        async def run(node: BaseNode) -> ChunkExtraction:
            async with semaphore:
                return await self.extract_chunk(node)

        # Si un chunk falla se terminan los demás, que quedan en la caché. Recién ahí se avisa: un
        # chunk vacío en silencio sería un hueco en el grafo que nadie notaría.
        results = await asyncio.gather(*(run(n) for n in nodes), return_exceptions=True)
        failed = {n.node_id: r for n, r in zip(nodes, results) if isinstance(r, BaseException)}
        if failed:
            detail = "; ".join(f"{k}: {type(v).__name__}: {str(v)[:150]}" for k, v in list(failed.items())[:5])
            raise ExtractionError(
                f"fallaron {len(failed)} de {len(nodes)} chunks (el resto quedó en caché). {detail}"
            ) from next(iter(failed.values()))
        return [attach(node, result) for node, result in zip(nodes, results)]

    def __call__(self, nodes: Sequence[BaseNode], **kwargs: Any) -> List[BaseNode]:
        return _run_sync(self.acall(nodes, **kwargs))


def attach(node: BaseNode, extraction: ChunkExtraction) -> BaseNode:
    """Convierte la extracción a `EntityNode` / `Relation`, donde `PropertyGraphIndex` los busca."""
    origin = {"source_chunk_id": node.node_id, "file_name": node.metadata.get("file_name", "")}
    entities = [
        EntityNode(name=e["name"], label=e["type"], properties={
            "entity_description": e["description"], "gleaning": e["gleaning"], "inferred": e["inferred"], **origin})
        for e in extraction.entities
    ]
    ids = {e.name: e.id for e in entities}  # EntityNode.id reemplaza las comillas del nombre
    relations = [
        Relation(label=RELATION_LABEL, source_id=ids[r["source"]], target_id=ids[r["target"]], properties={
            "relationship_description": r["description"], "strength": r["strength"],
            "gleaning": r["gleaning"], **origin})
        for r in extraction.relationships
    ]
    copy = node.model_copy(deep=True)
    # Se agrega a lo que haya puesto otro extractor antes, igual que hacen los de LlamaIndex.
    copy.metadata[KG_NODES_KEY] = copy.metadata.get(KG_NODES_KEY, []) + entities
    copy.metadata[KG_RELATIONS_KEY] = copy.metadata.get(KG_RELATIONS_KEY, []) + relations
    return copy


def extraction_records(nodes: Sequence[BaseNode]) -> List[Dict[str, Any]]:
    """Una fila por chunk, en JSON simple, con lo que dejó el extractor."""
    return [{
        "chunk_id": n.node_id,
        "entities": [{"name": e.name, "type": e.label, **e.properties} for e in n.metadata.get(KG_NODES_KEY, [])],
        "relationships": [{"source": r.source_id, "target": r.target_id, **r.properties}
                          for r in n.metadata.get(KG_RELATIONS_KEY, [])],
    } for n in nodes]


def save_extractions(nodes: Sequence[BaseNode], path: Union[str, Path]) -> Path:
    """Guarda un `.jsonl` para leer a mano. No es caché: se reescribe siempre y nada lo consulta."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in extraction_records(nodes)),
                    encoding="utf-8")
    return path
