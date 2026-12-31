# Roadmap — PoC de GraphRAG extendiendo `PropertyGraphIndex` (LlamaIndex)

> **Referencia base:** *"From Local to Global: A Graph RAG Approach to Query-Focused Summarization"* (Microsoft Research, [arXiv:2404.16130](https://arxiv.org/pdf/2404.16130)).
> **Enfoque elegido:** **Opción A** — extender `PropertyGraphIndex` de LlamaIndex sobre **Neo4j**, reutilizando el stack actual (`LlamaParse`, `Neo4jPropertyGraphStore`, `OpenRouterLLM`, `baai/bge-m3`) e implementando de forma explícita las piezas que faltan para acercarse al paper.
> **Principio rector:** Esta PoC tiene un objetivo **didáctico**. Cada fase combina *qué construir*, *qué conceptos entender* y *cómo verificar empíricamente* el efecto de cada decisión frente a un baseline.

---

## Arquitectura objetivo

```mermaid
flowchart LR
    A["Corpus ampliado (data/)"] --> B["Parsing y Chunking (LlamaParse + SentenceSplitter)"]
    B --> C["GraphRAGExtractor (Entidades, Relaciones, Descripciones, Gleanings)"]
    C --> D["Consolidacion (Element Summaries por entidad y relacion)"]
    D --> E["Neo4j + GraphRAGStore (PropertyGraphIndex)"]
    E --> F["Leiden jerarquico (Comunidades C0, C1, C2)"]
    F --> G["Community Summaries (Bottom-Up)"]
    G --> H["Global Search (Map-Reduce)"]
    E --> I["Local Search (Vector + Vecindario + Comunidad)"]
    H --> J["Evaluacion comparativa vs. Baselines"]
    I --> J
```

### Estructura de archivos sugerida (a construir progresivamente)

```text
graph_rag/
├── AGENTS.md                  # Contexto y reglas didácticas para agentes
├── roadmap.md                 # Este plan paso a paso
├── docker-compose.yml         # Neo4j + plugin APOC
├── requirements.txt           # Dependencias (venv en .venv)
├── fallback_llm.py            # Histórico: solo lo usa main.ipynb
├── data/                      # Corpus de documentos + inventario README.md
├── cache/                     # Artefactos intermedios cacheados (JSON/Parquet)
├── logs/                      # Telemetría de llamadas al LLM (JSONL)
├── src/                       # Módulos reutilizables (LLM, telemetría, extractor, store, query engine)
└── notebooks/
    ├── main.ipynb             # Prototipo histórico (no sobrescribir)
    ├── baselines/             # standard_rag.ipynb y local_graph_llamaindex.ipynb
    ├── 02_indexing.ipynb      # Extracción rica, gleanings y consolidación
    ├── 03_communities.ipynb   # Leiden jerárquico y resúmenes bottom-up
    └── 04_retrieval_eval.ipynb # Map-Reduce global, Local Search y comparación
```

---

## Fase 0 — Curación y Ampliación del Corpus (`data/`)

**Por qué es clave:** Actualmente `data/` contiene 8 PDFs muy focalizados en un mismo subtema de agentes LLM (*razonamiento*: `Chain-of-Thought.pdf`, `Tree-of-Thoughts.pdf`; *reflexión*: `ReAct.pdf`, `Reflexion.pdf`, `Self-Reflection in LLM Agents.pdf`; *herramientas*: `Toolformer.pdf`, `Gorilla.pdf`, `HuggingGPT.pdf`). Al pertenecer a un nicho tan acotado, el grafo tiende a ser pequeño y denso en una sola dirección, lo que **atenúa** la ventaja real de Leiden (descubrir comunidades diferenciadas) y del *Map-Reduce* global (sintetizar temas heterogéneos).

**Conceptos clave a dominar:**
- Qué tipo de corpus hace brillar a GraphRAG (*corpus multi-tema con puentes transversales* entre entidades compartidas).
- Diferencia entre preguntas **locales** (*lookup*), **relacionales / multi-hop** (saltos entre entidades) y **globales / de sensemaking** (*Query-Focused Summarization*, QFS).

**Tareas:**
- [x] **Ampliar `data/` con documentos de ejes complementarios** que generen comunidades claramente separables pero conectadas por modelos (`GPT-4`, `Llama`), métricas (`Accuracy`, `Success Rate`), benchmarks y problemas compartidos (`Hallucination`, `Long-horizon planning`, `Cost`):
  - [x] **Eje 1 — Memoria y Planificación de Largo Plazo:** agregar 1–2 papers (ej. *Generative Agents*, *MemGPT* o *Voyager*).
  - [x] **Eje 2 — Sistemas Multi-Agente:** agregar 1–2 papers (ej. *AutoGen*, *MetaGPT* o *CAMEL*).
  - [x] **Eje 3 — Evaluación, Benchmarks y Seguridad/Riesgos en Agentes:** agregar 1–2 papers (ej. *AgentBench*, *SWE-bench*, o trabajos sobre seguridad, *prompt injection* y alucinaciones en agentes).
  - [x] **Eje 4 — Fuentes Heterogéneas / Surveys:** agregar al menos un survey panorámico de LLM Agents y/o guías técnicas de ingeniería (ej. artículos de arquitectura de agentes en Markdown/PDF) para demostrar integración multi-fuente más allá de papers individuales.
- [x] **Definir dos cortes del corpus** para agilizar las pruebas e iteración:
  - [x] **Subset "mini" (3–4 documentos de ejes distintos)** para iterar y depurar rápido (ej. 1 de razonamiento, 1 de herramientas, 1 de memoria/multi-agente).
  - [x] **Corpus completo (~12–16 documentos)** para la ejecución y demostración final.
- [x] **Crear `data/README.md`** con el inventario de cada documento (título, eje temático, tipo de fuente, extensión aproximada en páginas/tokens, y si pertenece al subset "mini").
- [x] **Redactar un set de evaluación fijo** (9–15 preguntas en total, 3–5 por categoría) en un archivo dedicado (ej. `eval_questions.json` o sección de `data/README.md`):
  - [x] **Locales:** hechos puntuales dentro de un único documento.
  - [x] **Relacionales / Multi-hop:** requieren conectar hallazgos o entidades entre 2+ documentos (ej. técnicas que combinan reflexión + uso de herramientas o abordan el mismo problema en distintos dominios).
  - [x] **Globales / Sensemaking:** requieren sintetizar todo el corpus (ej. taxonomía de familias de técnicas, tensiones/trade-offs recurrentes, brechas de evaluación compartidas).

**Criterio de verificación / entregable:**
- `data/` con corpus ampliado y `data/README.md` completo.
- Lista cerrada de preguntas de evaluación categorizadas antes de tocar código de indexación (evita sesgar el diseño a las pruebas).

---

## Fase 1 — Entorno, Infraestructura, Caché y Baselines

**Conceptos clave a dominar:**
- Qué hace realmente LlamaIndex por defecto en `PropertyGraphIndex` (`SimpleLLMPathExtractor` + `ImplicitPathExtractor`, `LLMSynonymRetriever` + `VectorContextRetriever`, `path_depth=1`).
- Por qué la **caché por etapa** es indispensable cuando un pipeline llama al LLM múltiples veces (extracción, *gleanings*, consolidación, resúmenes de comunidades, Map-Reduce).
- Trade-off del tamaño de chunk (*chunk size*): chunks pequeños (~512–600 tokens, como en el paper) mejoran el *recall* de extracción pero multiplican llamadas al LLM; chunks grandes reducen llamadas pero aumentan omisiones.
- Por qué `main.ipynb` tenía detalles a corregir: (1) doble envoltorio `as_structured_llm` + `SchemaLLMPathExtractor`, (2) ausencia de `SentenceSplitter` explícito y riesgo de doble extracción al no pasar `kg_extractors=[ImplicitPathExtractor()]` en `PropertyGraphIndex(nodes=...)`.

**Tareas:**
- [x] **Levantar y verificar Neo4j** con `docker compose up -d` (validar acceso a UI `http://localhost:7474`, conexión Bolt `bolt://localhost:7687` con `neo4j/secure_password`, y plugin APOC activo).
- [x] **Instalar y verificar dependencias de grafos y visualización** en el entorno virtual (`.venv`): `networkx`, `graspologic` *(o alternativa `igraph` + `leidenalg` si hay conflictos de versión)* y opcionalmente `pyvis` para visualización interactiva.
- [x] **LLM solo-OpenRouter con telemetría** (`src/openrouter_llm.py` + `src/telemetry.py`; reemplaza al fallback multi-provider, `fallback_llm.py` queda solo para `main.ipynb`):
  - [x] *Retry* con *exponential backoff* + jitter ante errores transitorios de red, timeouts, HTTP `429`/`5xx` y JSON cortado.
  - [x] Telemetría por intento y por etapa: costo en USD, tokens, latencia, reintentos y errores, con logging y persistencia en `logs/*.jsonl`.
  - [x] Verificar con llamadas reales: `.venv/bin/python scripts/check_llm.py`.
- [x] **Diseñar una utilidad de caché persistente por etapa** (`src/cache.py`) en `cache/` (un JSON por elemento, indexado por hash del input + parámetros) para: nodos/chunks parseados, extracciones crudas por chunk, descripciones consolidadas, comunidades Leiden, resúmenes de comunidades y resultados de consultas.
- [x] **Preservar `notebooks/main.ipynb`** como referencia histórica sin sobrescribirlo.
- [x] **Construir `notebooks/baselines/`** con dos baselines reproducibles sobre el mismo set de preguntas (primero en subset "mini"):
  - [x] **Baseline 1 — RAG vectorial estándar (`VectorStoreIndex`)** con `SentenceSplitter` explícito y `similarity_top_k` documentado. → `standard_rag.ipynb`
  - [x] **Baseline 2 — `PropertyGraphIndex` estándar** (recuperación local, corrigiendo los 3 puntos de `main.ipynb`: sin doble `as_structured_llm`, con `SentenceSplitter` explícito y `kg_extractors=[ImplicitPathExtractor()]` al pasar nodos ya extraídos). → `local_graph_llamaindex.ipynb`
- [x] Registrar respuestas, latencia y consumo aproximado de tokens de ambos baselines para compararlos en la Fase 6. → `results/*.json`, con `src/evaluation.py`.

**Criterio de verificación / entregable:**
- Neo4j operativo y verificado.
- Caché funcionando (segunda ejecución de ingesta sin llamadas repetidas al LLM).
- `notebooks/baselines/` ejecutados con tabla inicial de resultados y costos.

---

## Fase 2 — Extracción Rica de Entidades y Relaciones (`GraphRAGExtractor`)

**Conceptos clave a dominar:**
- Diferencia entre **esquema cerrado** (`SchemaLLMPathExtractor` con `Literal`/Pydantic estricto) vs. **esquema abierto/guiado** (como en el paper: lista orientativa de tipos de entidades y relaciones libres).
- Por qué extraer **descripciones narrativas** y un peso **`strength`** en cada arista es crucial para los resúmenes de comunidades y la detección de comunidades ponderadas.
- Qué son los **Gleanings** (re-extracción iterativa) y por qué los LLMs pierden entidades en chunks densos.
- Qué son los **Claims / Covariates** (afirmaciones fácticas con sujeto, objeto, tipo, estado y evidencia) en el paper.

**Tareas:**
- [x] **Implementar `GraphRAGExtractor` como `TransformComponent` custom** (en `src/extractor.py`) compatible con `IngestionPipeline` y `PropertyGraphIndex`:
  - [x] Diseñar prompt de extracción inspirado en el paper que devuelva **entidades** `(entity_name, entity_type, entity_description)` y **relaciones** `(source, target, relationship_description, strength)`.
  - [x] Usar **`structured_outputs` (`response_format` JSON Schema + validación Pydantic)** para la extracción de entidades y relaciones (compatible con `OpenRouterLLM` aunque `is_function_calling_model=False`; el modelo actual `openai/gpt-oss-120b` puede reemplazarse por otro con mejor soporte si hace falta). Incluir manejo de truncamiento y reintento ante errores de validación.
  - [x] Guardar los metadatos extraídos (`entity_description`, `relationship_description`, `strength`, `source_chunk_id`) en los objetos `EntityNode` / `Relation` de LlamaIndex (`KG_NODES_KEY` / `KG_RELATIONS_KEY`).
- [x] **Implementar `max_gleanings` configurable** (0, 1, 2): segunda/tercera pasada sobre el mismo chunk preguntando si quedaron entidades o relaciones omitidas, deduplicando contra lo ya extraído.
- [x] **Experimento didáctico en `notebooks/02_indexing.ipynb`:** comparar extracción en 2–3 chunks con `max_gleanings=0` vs. `1` (y `chunk_size` ~600 vs. ~1200) midiendo cantidad de entidades/relaciones nuevas, calidad de descripciones y costo en tokens. → Se eligió `chunk_size=600` y `max_gleanings=1`. Los tamaños se compararon sobre *Toolformer* entero.
- [ ] *(Opcional)* **Extracción de Claims / Covariates** como nodos o propiedades asociadas a entidades (ej. resultados cuantitativos en benchmarks: *"Reflexion alcanzó X% en AlfWorld"*).

**Criterio de verificación / entregable:**
- Módulo `src/extractor.py` documentado y testeado en el subset "mini".
- Salida intermedia inspeccionable y cacheada en `cache/` mostrando ejemplos reales de entidades, relaciones, descripciones y pesos extraídos.

---

## Fase 3 — Consolidación de Elementos (*Element Summaries*) e Inserción en Neo4j

**Conceptos clave a dominar:**
- **Entity Resolution básica:** cómo menciones como `"CoT"`, `"Chain-of-Thought"` y `"chain of thought"` fragmentan el grafo si no se normalizan/agrupan.
- **Element Summaries:** consolidar múltiples descripciones de una misma entidad (o relación entre el mismo par de entidades) provenientes de distintos chunks en una única descripción coherente.
- Diferencia entre un **Labeled Property Graph** (Neo4j, con nodos de chunk, nodos de entidad, múltiples tipos de aristas y metadatos) y el **grafo homogéneo ponderado** que necesita Leiden.

**Tareas:**
- [ ] **Implementar normalización y consolidación de entidades y relaciones** (en `src/consolidator.py`):
  - [ ] Filtrar el ruido detectado en la Fase 2: personas y objetos de las trayectorias de ejemplo del apéndice de ReAct, casi todos con tipo `OTHER` y pocas conexiones.
  - [ ] Elegir un único tipo por entidad cuando las menciones no coinciden (ej. `ReAct`: `AGENT_FRAMEWORK` 40, `TECHNIQUE` 31).
  - [ ] Normalización determinística inicial (case folding, espacios, puntuación; documentar limitaciones y mejoras posibles como resolución semántica por embeddings).
  - [ ] Agrupación de descripciones por entidad y por par `(source, target)` (conservando trazabilidad a todos los `chunk_id` de origen).
  - [ ] Resumen con LLM (*Element Summary*) únicamente cuando una entidad/relación acumule múltiples descripciones distintas (evita llamadas redundantes cuando solo hay una descripción).
  - [ ] Agregación del peso `strength` de aristas repetidas (ej. suma o media ponderada, documentando la decisión).
- [ ] **Insertar el grafo consolidado en Neo4j** mediante `PropertyGraphIndex(nodes=..., property_graph_store=graph_store, kg_extractors=[ImplicitPathExtractor()])` garantizando embeddings en nodos/chunks y relaciones de procedencia (`MENTIONS`).
- [ ] **Inspeccionar el grafo en Neo4j Browser** (documentar consultas Cypher didácticas en `notebooks/02_indexing.ipynb`):
  - [ ] Conteo de nodos, relaciones, densidad y componentes conexas.
  - [ ] Top entidades por grado (*hubs* y **nodos puente** que conectan distintos papers/ejes).
  - [ ] Ejemplos de descripciones consolidadas antes y después del resumen.

**Criterio de verificación / entregable:**
- Grafo consolidado persistido en Neo4j sin duplicados obvios y con `entity_description`, `relationship_description` y `strength` en propiedades.
- Captura/listado de consultas Cypher mostrando nodos puente entre documentos distintos.

---

## Fase 4 — Comunidades Jerárquicas (Leiden) y Resúmenes *Bottom-Up* (`GraphRAGStore`)

**Conceptos clave a dominar:**
- **Modularidad** y qué significa detectar una "comunidad" en un grafo.
- **Algoritmo de Leiden vs. Louvain:** por qué el paper elige Leiden (garantiza comunidades internamente conectadas y produce particiones jerárquicas de mejor calidad).
- **Jerarquía de comunidades** (`C0` macro-temas, `C1` subcomunidades intermedias, `C2` comunidades granulares) y efecto del parámetro de resolución / tamaño máximo.
- **Sumarización *bottom-up*:** resumir primero las comunidades hoja con entidades/relaciones reales y usar esos resúmenes para sintetizar comunidades padre cuando los elementos crudos superan la ventana de contexto.

**Tareas:**
- [ ] **Implementar `GraphRAGStore` heredando de `Neo4jPropertyGraphStore`** (en `src/graphrag_store.py`) con un método `build_communities()`:
  - [ ] Exportar entidades, relaciones y pesos (`strength`) desde Neo4j a un grafo no dirigido en `networkx`.
  - [ ] Ejecutar **Leiden jerárquico** (`graspologic.partition.hierarchical_leiden` o equivalente en `igraph`/`leidenalg`) generando niveles `C0`, `C1`, `C2` (ajustando parámetros según el tamaño del corpus para que la jerarquía sea legible y significativa).
  - [ ] Persistir la estructura en Neo4j mediante nodos `:Community` (con propiedades `community_id`, `level`, `title`, `summary`, `findings`, `rating`) y relaciones `:IN_COMMUNITY` (entidad → comunidad) y `:PARENT_COMMUNITY` (subcomunidad → comunidad padre), además de caché local.
- [ ] **Implementar la generación *bottom-up* de *Community Summaries*** (siguiendo el prompt estructurado del paper):
  - [ ] Ordenar entidades/relaciones dentro de cada comunidad por grado o peso para priorizar la información más importante si se acerca al límite de tokens.
  - [ ] Si los detalles caben en la ventana de presupuesto definida, resumir desde entidades + relaciones; si no, sustituir sub-regiones por los resúmenes de sus **subcomunidades** ya generados.
  - [ ] Producir salida estructurada por comunidad: `title`, `summary`, `rating` (0–10 importancia/impacto), `rating_explanation`, `findings`.
- [ ] **Notebook didáctico `notebooks/03_communities.ipynb`:**
  - [ ] Mostrar estadísticas por nivel (cuántas comunidades hay en `C0`, `C1`, `C2`, distribución de tamaños, modularidad).
  - [ ] Inspeccionar manualmente 2–3 comunidades completas (sus nodos, aristas más fuertes y el reporte generado) para verificar coherencia temática con los ejes del corpus.

**Criterio de verificación / entregable:**
- Nodos `:Community` y jerarquía guardados en Neo4j y en `cache/`.
- Comunidades con sentido temático claro (verificable cualitativamente al revisar sus títulos, entidades y resúmenes en `03_communities.ipynb`).

---

## Fase 5 — Motor de Consulta (`GraphRAGQueryEngine`: Global Map-Reduce + Local Search)

**Conceptos clave a dominar:**
- **Query-Focused Summarization (QFS):** responder a una pregunta global sintetizando *todo* el corpus en lugar de recuperar `top_k` fragmentos.
- **Map-Reduce sobre resúmenes de comunidades:** paralelización lógica, mezcla aleatoria (*shuffle*) para evitar sesgos de posición, puntuación de utilidad `0–100`, descarte de `0` y síntesis final.
- **Global Search vs. Local Search vs. DRIFT Search:** qué tipo de pregunta conviene a cada estrategia y cuál es su costo en tokens/latencia.

**Tareas:**
- [ ] **Implementar `GlobalSearchEngine` (Map-Reduce)** (en `src/query_engine.py`, integrable como `CustomQueryEngine` de LlamaIndex):
  - [ ] Permitir elegir el nivel jerárquico (`level=0`, `1`, `2`).
  - [ ] Mezclar aleatoriamente (*shuffle*) los resúmenes del nivel elegido y empaquetarlos en lotes que respeten la ventana de contexto y el tamaño de lote configurado.
  - [ ] **Fase Map:** por cada lote, pedir al LLM una lista de *key points* que ayuden a responder la pregunta, cada uno con un **`score` de 0 a 100** y referencia a los `community_id` usados. Descartar puntos con `score == 0`.
  - [ ] **Fase Reduce:** ordenar todos los puntos útiles de mayor a menor score, truncar al presupuesto de contexto y sintetizar una respuesta global estructurada preservando trazabilidad a las comunidades.
  - [ ] Devolver metadatos observables (`intermediate_points`, `communities_used`, `llm_calls`, `latency`, `estimated_tokens`) para poder estudiar cómo "pensó" el sistema.
- [ ] **Implementar `LocalSearchEngine` enriquecido con comunidad:**
  - [ ] Reutilizar el `VectorContextRetriever` de `PropertyGraphIndex` para ubicar las entidades semilla por similitud semántica.
  - [ ] Expandir su vecindario en Neo4j (`path_depth=1` o `2`) trayendo descripciones consolidadas de entidades/relaciones.
  - [ ] Adjuntar el **resumen de la comunidad** a la que pertenecen las entidades semilla + los **chunks de texto fuente** originales.
  - [ ] Sintetizar la respuesta final respetando un presupuesto de tokens.
- [ ] *(Opcional)* **Router Local vs. Global:** clasificador simple con LLM que elija entre `LocalSearchEngine` y `GlobalSearchEngine` según si la pregunta es puntual/relacional o panorámica/global.
- [ ] *(Opcional / Bonus)* **Exploración conceptual de DRIFT Search:** documentar (o prototipar mínimamente) cómo se combinaría un punto de entrada en comunidades (*primer*) con rondas iterativas de búsqueda local.

**Criterio de verificación / entregable:**
- `src/query_engine.py` funcionando con trazabilidad completa de pasos intermedios (puntos Map con sus puntajes 0–100 y fuentes citadas).
- Ejecución exitosa sobre las 3 categorías de preguntas del set de evaluación.

---

## Fase 6 — Evaluación Comparativa, Visualización y Síntesis Didáctica

**Conceptos clave a dominar:**
- Cómo evaluar respuestas de RAG global donde no existe una única "respuesta corta correcta" (rúbrica del paper: *Comprehensiveness*, *Diversity*, *Empowerment*, *Directness*).
- Cuándo **SÍ** se justifica el costo de indexación/consulta de GraphRAG y cuándo **NO** (RAG vectorial o `PropertyGraphIndex` local siguen siendo mejores en costo/latencia para muchos casos).

**Tareas:**
- [ ] **Ejecutar el benchmark completo en `notebooks/04_retrieval_eval.ipynb`** sobre la batería de preguntas de la Fase 0 comparando:
  1. Baseline 1: `VectorStoreIndex` (RAG vectorial clásico).
  2. Baseline 2: `PropertyGraphIndex` estándar (recuperación local).
  3. GraphRAG **Local Search** (grafo enriquecido + resumen de comunidad + chunks).
  4. GraphRAG **Global Search** (probando al menos dos niveles de la jerarquía, ej. `C0` vs. `C1`).
- [ ] **Evaluar cualitativa y cuantitativamente:**
  - [ ] Rúbrica inspirada en el paper (puntuar o comparar por pares en *Comprehensiveness*, *Diversity*, *Empowerment* y *Directness* — puede hacerse revisión humana y/o *LLM-as-a-Judge* documentando el sesgo).
  - [ ] Tabla comparativa de **costos operativos**: llamadas LLM en indexación, llamadas LLM por consulta, tokens estimados y latencia.
- [ ] **Visualizar el grafo y sus comunidades:**
  - [ ] Generar una visualización coloreada por comunidad (exportación HTML interactiva con `pyvis` o vistas estilizadas en Neo4j Browser) resaltando los nodos puente entre ejes temáticos.
- [ ] **Redactar un cierre / informe de aprendizajes** (al final de `04_retrieval_eval.ipynb` o en un `summary.md`):
  - [ ] Qué diferencias reales se observaron entre el prototipo original (`main.ipynb`) y el GraphRAG extendido.
  - [ ] Ejemplos concretos donde Vector RAG falló y Global Search acertó (y viceversa).
  - [ ] Limitaciones encontradas (calidad de *entity resolution*, alucinaciones en resúmenes encadenados, latencia/costo) y próximos pasos posibles en producción (actualizaciones incrementales, resolución semántica, LazyGraphRAG/DRIFT).

**Criterio de verificación / entregable:**
- `04_retrieval_eval.ipynb` con resultados comparativos reproducibles, tabla de costos y visualización de comunidades.
- Conclusiones didácticas documentadas sobre cuándo aplicar cada arquitectura.
