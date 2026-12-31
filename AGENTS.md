# AGENTS.md — Guía y Contexto de la PoC de GraphRAG

Este documento brinda el contexto, los principios y las convenciones que cualquier agente debe seguir al trabajar dentro de `graph_rag/`.

---

## 1. Propósito y contexto de la PoC

- **Qué estamos construyendo:** Una Prueba de Concepto (PoC) de **GraphRAG** basada en el paper de Microsoft Research *"From Local to Global: A Graph RAG Approach to Query-Focused Summarization"* ([arXiv:2404.16130](https://arxiv.org/pdf/2404.16130)).
- **Enfoque elegido (Opción A):** Extender `PropertyGraphIndex` de **LlamaIndex** sobre **Neo4j**, implementando de forma explícita los componentes que no vienen de fábrica:
  1. Extracción rica de entidades/relaciones con descripciones narrativas, peso (`strength`) y *gleanings*.
  2. Consolidación de descripciones (*element summaries*) e inserción limpia en Neo4j.
  3. Detección jerárquica de comunidades con **Leiden** y sumarización *bottom-up* (`GraphRAGStore`).
  4. Motor de consulta dual: **Global Search (Map-Reduce)** sobre resúmenes de comunidades + **Local Search** enriquecido con comunidad.
- **Hoja de ruta:** Seguir el plan paso a paso definido en [`roadmap.md`](./roadmap.md). Mantener actualizados los checkboxes (`- [x]`) a medida que se completen y verifiquen tareas.

---

## 2. Objetivo didáctico (REGLA PRIORITARIA)

> **El objetivo principal de esta PoC es didáctico, no solo producir código funcional.**
> La implementación es el vehículo para entender en profundidad cómo y por qué funciona GraphRAG, y en qué se diferencia de RAG vectorial y de `PropertyGraphIndex` estándar.

Al ejecutar o asistir en cualquier tarea de `roadmap.md`, el agente **debe cumplir** estas prácticas:

1. **Explicar el *por qué*, no solo el *qué*:** Antes o junto con cada pieza de código (tanto en las respuestas al usuario como en celdas Markdown de los notebooks y docstrings), explicar qué problema resuelve, qué alternativa existe y cuáles son sus *trade-offs* (calidad vs. costo en tokens vs. latencia vs. complejidad).
2. **Desglosar tecnicismos en contexto:** Definir en lenguaje claro cada concepto técnico la primera vez que aparece, aterrizándolo con ejemplos concretos del corpus del proyecto. Prestar especial atención a:
   - *Query-Focused Summarization (QFS)* y preguntas *locales* vs. *multi-hop* vs. *globales*.
   - Esquema cerrado vs. esquema abierto/guiado y *Property Graph* (`EntityNode`, `Relation`, `path_depth`).
   - *Gleanings* (re-extracción iterativa) y *recall* de extracción.
   - *Entity resolution* y *element summaries* (consolidación de descripciones).
   - *Modularidad*, algoritmo de **Leiden** vs. **Louvain**, y jerarquías de comunidades (`C0`, `C1`, `C2`).
   - Sumarización *bottom-up* de comunidades.
   - **Map-Reduce** sobre resúmenes (shuffle, lotes, puntuación de utilidad `0–100`, reduce).
   - *Global Search* vs. *Local Search* vs. *DRIFT Search*.
3. **Hacer observables los pasos intermedios:** No ocultar el pipeline en cajas negras. Mostrar/imprimir ejemplos reales de:
   - Prompts enviados al LLM y respuestas crudas parseadas.
   - Entidades y relaciones antes y después de *gleanings* y antes/después de consolidación.
   - Estadísticas y miembros reales de comunidades detectadas por Leiden + sus resúmenes.
   - En Global Search: los puntos intermedios de la fase Map con su score `0–100`, qué se descartó y qué llegó a la fase Reduce.
4. **Contrastar con el paper y con LlamaIndex por defecto:** En cada componente, indicar brevemente a qué etapa del paper `2404.16130` corresponde y qué habría hecho `PropertyGraphIndex` si no lo hubiéramos extendido.
5. **Preferir claridad sobre sobre-ingeniería:** Código legible, modular y fácil de inspeccionar en notebooks, evitando abstracciones innecesarias que dificulten seguir el flujo de datos.
6. **Persistir siempre las explicaciones de fase en `docs/`:** cada vez que se redacte la explicación didáctica y técnica de una fase (o subtema extenso), guardarla automáticamente en `docs/fase<N>.md` (carpeta ya listada en `.gitignore`).

---

## 3. Estructura del proyecto y stack tecnológico

### Archivos actuales
- `roadmap.md`: Plan maestro por fases (Fase 0 a Fase 6).
- `AGENTS.md`: Este archivo.
- `docker-compose.yml`: Servicio `neo4j:2026.11.0` con plugin `apoc`, credenciales `neo4j/secure_password`, UI en puerto `7474` y Bolt en `7687`.
- `src/openrouter_llm.py`: `OpenRouterLLM`, **único LLM a usar en código nuevo**. Un solo modelo (`openai/gpt-oss-120b`, configurable con `OPENROUTER_MODEL`) y un solo proveedor (`crusoe`, configurable con `OPENROUTER_PROVIDER`; no usar `google-vertex`: a veces corta el final de las respuestas), reintentos con backoff y API key paga con créditos, por lo que no hay que recortar el diseño por TPM/RPM.
- `src/telemetry.py`: costo, tokens, latencia y errores por intento. Envolver **siempre** las llamadas en `with stage("nombre"):` para atribuir el gasto, y mirar `telemetry.summary()`.
- `src/cache.py`: `DiskCache`, un JSON por elemento en `cache/<etapa>/<hash de las entradas>.json`. `OpenRouterLLM` ya la usa sola; para lo demás, `cache.get_or_compute(etapa, entradas, funcion)`. Incluir en `entradas` **todo** lo que afecte el resultado. En la telemetría, comparar arquitecturas con `costo_sin_cache_usd`, no con `costo_usd`.
- `src/ingestion.py`: `load_chunks(mini=True)` devuelve los chunks del corpus, con parseo cacheado e IDs estables. Descarta desde las referencias hasta el apéndice (`strip_references`); el apéndice se conserva.
- `src/embeddings.py`: `OpenRouterEmbedding`, con la misma caché y telemetría que el LLM.
- `src/evaluation.py`: `run_questions(query_engine, ...)` mide igual todos los sistemas (respuesta, contexto, tokens, costo, latencia) y `save_results` los guarda en `results/<sistema>.json`.
- `src/graph_db.py`: `prepare_graph(store, nombre)`. Llamarla **siempre** antes de construir un grafo: Neo4j guarda uno solo y así no se mezclan ni se borra otro sin querer.
- `src/extractor.py`: `GraphRAGExtractor`, chunk → entidades y relaciones con descripción y `strength`, con `structured_outputs` y gleanings. No llamarlo dentro de otro `stage`: usa sus propias etapas (`extraccion` y `extraccion_gleaning`), y de ellas depende la caché. Deja el resultado en `node.metadata`; **no insertar esos nodos en Neo4j sin consolidar antes** (Fase 3), porque cada descripción pisaría a la anterior. Cambiar el prompt obliga a pagar de nuevo la extracción.
- `notebooks/02_indexing.ipynb`: experimentos de gleanings y tamaño de chunk, y extracción del subset mini.
- `notebooks/baselines/`: `standard_rag.ipynb` y `local_graph_llamaindex.ipynb`, ejecutados sobre el subset mini.
- `fallback_llm.py`: wrapper multi-provider anterior. Se conserva solo porque lo importa `main.ipynb`.
- `data/`: Corpus inicial de 8 PDFs sobre agentes LLM (`Chain-of-Thought.pdf`, `Tree-of-Thoughts.pdf`, `ReAct.pdf`, `Reflexion.pdf`, `Self-Reflection in LLM Agents.pdf`, `Toolformer.pdf`, `Gorilla.pdf`, `HuggingGPT.pdf`). Se ampliará en la Fase 0.
- `notebooks/main.ipynb`: Prototipo previo con `LlamaParse` + `SchemaLLMPathExtractor` + `Neo4jPropertyGraphStore`. **Conservar como referencia histórica; no sobrescribir.**
- `docs/`: Apuntes didácticos por fase (`fase1.md`, `fase2.md`, ...), excluidos de Git en `.gitignore`.

### Estructura objetivo recomendada
- `src/`: Módulos Python reutilizables y bien documentados (`extractor.py`, `consolidator.py`, `graphrag_store.py`, `query_engine.py`, utilidades de caché).
- `notebooks/`: Notebooks narrativos numerados (`baselines/`, `02_indexing.ipynb`, `03_communities.ipynb`, `04_retrieval_eval.ipynb`) con explicaciones Markdown didácticas intercaladas con código e inspección de salidas.
- `cache/`: Artefactos intermedios persistidos (JSON/Parquet) por etapa para evitar recomputar llamadas al LLM.

### Stack técnico
- **Lenguaje / entorno:** Python 3.12 (venv en `.venv/`).
- **Framework RAG:** LlamaIndex (`PropertyGraphIndex`, `IngestionPipeline`, `SentenceSplitter`, `Neo4jPropertyGraphStore`, `VectorStoreIndex`).
- **Parsing:** `LlamaParse` (`result_type="markdown"`).
- **Base de datos de grafos:** Neo4j (`bolt://localhost:7687`, `neo4j/secure_password`) + APOC.
- **Embeddings:** `baai/bge-m3` vía OpenRouter (`OpenRouterEmbedding`, 1.024 dimensiones, hasta 8.192 tokens).
- **LLM:** `OpenRouterLLM` (solo OpenRouter).
- **Análisis de grafos / comunidades:** `networkx` + `graspologic` (o `igraph` + `leidenalg` como alternativa). Visualización opcional: `pyvis` o Neo4j Browser.

---

## 4. Convenciones técnicas y cuidados críticos

1. **Caché por etapa, reproducibilidad y pruebas rápidas:**
   - Se dispone de **API key paga con créditos en OpenRouter**, por lo que no es necesario restringir el diseño ni recortar *gleanings*, resúmenes o lotes por límites de API gratuita.
   - Aun así, conviene cachear en disco cada etapa intermedia (`cache/`) por **reproducibilidad, velocidad de iteración y depuración** (evitar re-ejecutar pasos ya validados), y usar el subset "mini" (3–4 documentos) para probar cambios rápidamente antes de correr el corpus completo.
2. **Compatibilidad con `OpenRouterLLM` y `structured_outputs`:**
   - `OpenRouterLLM.metadata.is_function_calling_model` es `False`, por lo que no se usa *tool calling* nativo de LlamaIndex ni doble envoltorio (`llm.as_structured_llm(...)` pasado a un extractor que internamente vuelve a llamar `astructured_predict`, un bug detectado en `main.ipynb`).
   - **Decisión de Fase 2:** para la extracción de entidades y relaciones se usará **`structured_outputs`** (JSON Schema + Pydantic, p. ej. vía `response_format: {"type": "json_schema", "strict": true}` en OpenRouter). El modelo actual (`openai/gpt-oss-120b`) **no es una limitación**: si el modelo/proveedor no soporta bien `structured_outputs`, se puede reemplazar por otro mejor.
3. **Evitar trampas conocidas de `PropertyGraphIndex`:**
   - Definir siempre un `SentenceSplitter` explícito antes de extraer.
   - Si los nodos ya pasaron por un extractor en `IngestionPipeline`, pasar `kg_extractors=[ImplicitPathExtractor()]` al instanciar `PropertyGraphIndex(nodes=..., property_graph_store=...)`. **No sirve `kg_extractors=[]`:** el código hace `kg_extractors or [por defecto]`, y la lista vacía vuelve a ejecutar `SimpleLLMPathExtractor` (verificado en llama-index-core 0.14.26).
4. **No mezclar ni destruir baselines:**
   - Mantener `notebooks/main.ipynb` intacto.
   - No alterar archivos fuera de `graph_rag/` salvo necesidad explícita.
5. **Idioma:**
   - Documentación, explicaciones didácticas, celdas Markdown de notebooks, comentarios y respuestas al usuario: **en español**.
   - Prompts enviados al LLM: pueden redactarse **en inglés** cuando el corpus sea mayoritariamente en inglés (documentando por qué), o en español si el usuario lo solicita.
6. **Seguridad y secretos:**
   - Nunca imprimir ni hardcodear API keys (`GROQ_API_KEY`, `NVIDIA_API_KEY`, `OPENROUTER_API_KEY`, `HUGGINGFACE_API_KEY`, `LLAMA_CLOUD_API_KEY`). Leerlas siempre desde variables de entorno / `.env`.

---

## 5. Flujo de trabajo esperado por tarea

Cuando el usuario pida avanzar con una tarea o fase del roadmap:

1. **Ubicar la tarea** en `roadmap.md` y revisar sus dependencias/outputs previos.
2. **Encuadre didáctico breve:** explicar qué concepto del paper se va a construir, cómo se mapea a `PropertyGraphIndex` y qué vamos a observar para comprobar que funciona.
3. **Implementación limpia y observable:** escribir código modular (en `src/`) y/o notebook narrativo (en `notebooks/`), con caché en disco y logging de costos/llamadas.
4. **Verificación real:** ejecutar con datos reales (empezando por el subset "mini") e inspeccionar salidas intermedias para validar la calidad conceptual, no solo que el código no tire excepciones.
5. **Cierre didáctico:** resumir qué se aprendió, mostrar hallazgos concretos del corpus y marcar los ítems completados en `roadmap.md`.
