# Inventario del corpus (Fase 0)

> **Al indexar, excluir este `README.md`.** No es parte del corpus. Conviene cargar los documentos con una lista explícita de archivos (`input_files=[...]`) y no con todo el directorio.

> **Los documentos no están en el repo** (son de terceros). Descargarlos de los enlaces de la tabla y guardarlos en `data/` con el nombre de la columna *Archivo*.

16 documentos, unas 236.000 palabras (del orden de 310.000 tokens o más). Las páginas y palabras salen de `pdfinfo` y `pdftotext`, e incluyen referencias y apéndices.

Con Markdown parseado y sin referencias quedan unos 376.000 tokens: **815 chunks** de 600 tokens (100 de solapamiento), de los cuales **211** son del subset mini.

| Archivo | Título | Eje | Tipo | Págs. | Palabras | Mini |
|---|---|---|---|---|---|---|
| `Chain-of-Thought.pdf` | Chain-of-Thought Prompting Elicits Reasoning in LLMs ([2201.11903](https://arxiv.org/abs/2201.11903)) | Razonamiento | Paper | 43 | 22.843 | |
| `Tree-of-Thoughts.pdf` | Tree of Thoughts: Deliberate Problem Solving with LLMs ([2305.10601](https://arxiv.org/abs/2305.10601)) | Razonamiento | Paper | 14 | 8.420 | |
| `ReAct.pdf` | ReAct: Synergizing Reasoning and Acting ([2210.03629](https://arxiv.org/abs/2210.03629)) | Razonamiento / herramientas | Paper | 33 | 17.094 | ✅ |
| `Reflexion.pdf` | Reflexion: Language Agents with Verbal RL ([2303.11366](https://arxiv.org/abs/2303.11366)) | Reflexión | Paper | 19 | 9.234 | |
| `Self-Reflection in LLM Agents.pdf` | Self-Reflection in LLM Agents: Effects on Problem-Solving ([2405.06682](https://arxiv.org/abs/2405.06682)) | Reflexión | Paper | 14 | 6.364 | |
| `Toolformer.pdf` | Toolformer: LMs Can Teach Themselves to Use Tools ([2302.04761](https://arxiv.org/abs/2302.04761)) | Herramientas | Paper | 13 | 8.389 | ✅ |
| `Gorilla.pdf` | Gorilla: LLM Connected with Massive APIs ([2305.15334](https://arxiv.org/abs/2305.15334)) | Herramientas | Paper | 18 | 9.175 | |
| `HuggingGPT.pdf` | HuggingGPT: Solving AI Tasks with ChatGPT and its Friends ([2303.17580](https://arxiv.org/abs/2303.17580)) | Herramientas / orquestación | Paper | 27 | 13.694 | |
| `Generative Agents.pdf` | Generative Agents: Interactive Simulacra of Human Behavior ([2304.03442](https://arxiv.org/abs/2304.03442)) | Memoria y planificación | Paper | 22 | 19.992 | |
| `MemGPT.pdf` | MemGPT: Towards LLMs as Operating Systems ([2310.08560](https://arxiv.org/abs/2310.08560)) | Memoria | Paper | 13 | 8.574 | ✅ |
| `AutoGen.pdf` | AutoGen: Next-Gen LLM Applications via Multi-Agent Conversation ([2308.08155](https://arxiv.org/abs/2308.08155)) | Multi-agente | Paper | 43 | 25.052 | |
| `MetaGPT.pdf` | MetaGPT: Meta Programming for a Multi-Agent Framework ([2308.00352](https://arxiv.org/abs/2308.00352)) | Multi-agente | Paper | 29 | 11.479 | |
| `AgentBench.pdf` | AgentBench: Evaluating LLMs as Agents ([2308.03688](https://arxiv.org/abs/2308.03688)) | Evaluación | Benchmark | 58 | 28.847 | |
| `InjecAgent.pdf` | InjecAgent: Indirect Prompt Injections in Tool-Integrated Agents ([2403.02691](https://arxiv.org/abs/2403.02691)) | Seguridad | Benchmark | 36 | 17.428 | ✅ |
| `Survey-LLM-Autonomous-Agents.pdf` | A Survey on LLM based Autonomous Agents ([2308.11432](https://arxiv.org/abs/2308.11432)) | Panorámico | Survey | 42 | 22.619 | |
| `LLM-Powered-Autonomous-Agents (Weng).md` | [LLM Powered Autonomous Agents](https://lilianweng.github.io/posts/2023-06-23-agent/) (Lilian Weng) | Panorámico | Guía (blog en Markdown) | n/a | 6.557 | |

## Subset "mini"

`ReAct.pdf`, `Toolformer.pdf`, `MemGPT.pdf`, `InjecAgent.pdf`: unas 51.000 palabras (~70.000 tokens), cerca de un quinto del corpus.

- Cubre razonamiento, herramientas, memoria y seguridad, así que Leiden tiene temas distintos que separar.
- Tiene puentes entre documentos: InjecAgent evalúa agentes con *prompts* ReAct, y la mención de modelos como GPT-4 y de la llamada a herramientas cruza varios.
- Por qué importa: si el subset fuera de un solo tema, saldría una única gran comunidad y no se podría depurar la jerarquía ni el Map-Reduce.

## Qué observar en este corpus

- **Puentes transversales:** entidades compartidas (`GPT-4`, `ALFWorld`, `HumanEval`, `hallucination`, `planning`) conectan ejes distintos.
- **El survey y el blog** citan y resumen varios de los otros documentos. Ayudan a unir el grafo, pero generan descripciones repetidas de las mismas entidades: es buen material para la consolidación (Fase 3). También pueden convertirse en *hubs* que dominen las comunidades.
- **Ruido:** las referencias se descartan antes de cortar en chunks (`strip_references` en `src/ingestion.py`): 16 % de los tokens del corpus. Los apéndices se conservan, así que sus *prompts* de ejemplo todavía pueden crear entidades irrelevantes.

## Preguntas de evaluación

Están en [`../eval_questions.json`](../eval_questions.json), fuera de `data/` a propósito: si las respuestas esperadas se indexaran, la evaluación quedaría contaminada.
