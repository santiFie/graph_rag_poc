"""Carga del corpus: documento -> Markdown -> recorte de referencias -> chunks (con caché)."""

import logging
import re
from pathlib import Path
from typing import List, Optional, Tuple, Union

from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import TextNode

from .cache import DiskCache, hash_file

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
logger = logging.getLogger("graphrag.ingestion")

MINI = ["ReAct.pdf", "Toolformer.pdf", "MemGPT.pdf", "InjecAgent.pdf"]


def corpus_files(mini: bool = False) -> List[Path]:
    """Archivos del corpus. Excluye `data/README.md`, que es el inventario y no un documento."""
    if mini:
        return [DATA_DIR / name for name in MINI]
    return sorted(p for p in DATA_DIR.iterdir() if p.suffix in {".pdf", ".md"} and p.name != "README.md")


def parse_document(path: Union[str, Path], cache: Optional[DiskCache] = None,
                   refresh: bool = False) -> List[str]:
    """Devuelve el Markdown en bloques. LlamaParse no garantiza un bloque por página del PDF."""
    path = Path(path)
    if path.suffix == ".md":
        return [path.read_text(encoding="utf-8")]
    options = {"result_type": "markdown"}

    def parse() -> List[str]:
        from llama_parse import LlamaParse  # import tardío: es lento y con la caché llena no se usa

        pages = [d.text for d in LlamaParse(verbose=False, **options).load_data(str(path))]
        # LlamaParse informa algunos errores devolviendo una lista vacía: eso no debe cachearse.
        if not any(p.strip() for p in pages):
            raise RuntimeError(f"LlamaParse no devolvió texto para {path.name}")
        return pages

    inputs = {"file": path.name, "sha256": hash_file(path), "parser": "llama_parse", **options}
    return (cache or DiskCache()).get_or_compute("parseo", inputs, parse, refresh=refresh)


# Encabezados Markdown, tolerando negritas y numeración: "## References", "## **7. References**".
_REFERENCES = re.compile(r"^#+[ *]*(?:\d+\.?\s+)?(?:references|bibliography)[ *:]*$", re.I | re.M)
# "## Appendix", "## 8 Appendix", "## A Additional Results", "## A.1 ...". La "A" va en mayúscula y
# suelta, para no confundirla con una palabra que empiece con a.
_APPENDIX = re.compile(r"^#+[ *]*(?:(?:(?:\d+|[A-Z])\.?\s+)?(?i:appendix|appendices)\b|A[.:]?(?:\d+\.?)?\s+\S)", re.M)
_HEADING = re.compile(r"^#+ ", re.M)


def strip_references(text: str) -> Tuple[str, str]:
    """Quita desde las referencias hasta el apéndice, o hasta el final si no hay apéndice.

    Por qué: cada cita se volvería una entidad (autor, título, conferencia) sin relación con el
    contenido técnico. Serían cientos de nodos que ensucian las comunidades de Leiden.

    El apéndice se conserva. Devuelve `(texto_util, texto_descartado)` para poder revisar el corte.
    """
    start = _REFERENCES.search(text)
    if not start:
        return text, ""
    end = _APPENDIX.search(text, start.end())
    if not end and _HEADING.search(text, start.end()):
        # Hay secciones después, pero ninguna parece un apéndice: podría perderse contenido.
        logger.warning("hay secciones sin reconocer después de las referencias; se descartan")
    stop = end.start() if end else len(text)
    return text[:start.start()].rstrip() + "\n\n" + text[stop:], text[start.start():stop]


def chunk_document(name: str, pages: List[str], chunk_size: int = 600, chunk_overlap: int = 100,
                   cache: Optional[DiskCache] = None) -> List[TextNode]:
    """Une los bloques del parser, quita las referencias y corta en chunks.

    Se unen porque un corte entre bloques parte oraciones y deja chunks muy cortos. 600/100 son los
    valores del paper (sección 3.1.1).

    Los IDs son estables y legibles (`ReAct-600-100-0012`): por defecto LlamaIndex usa UUIDs al
    azar, y no se podría seguir un mismo chunk entre corridas ni entre etapas.
    """
    text, removed = strip_references("\n\n".join(pages))
    if not removed:
        logger.warning("%s: no se encontró una sección de referencias", name)

    def split() -> List[dict]:
        doc = Document(text=text, id_=name, metadata={"file_name": name})
        splitter = SentenceSplitter(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap,
            id_func=lambda i, _: f"{Path(name).stem}-{chunk_size}-{chunk_overlap}-{i:04d}",
        )
        return [n.to_dict() for n in splitter.get_nodes_from_documents([doc])]

    inputs = {"file": name, "text": text, "chunk_size": chunk_size, "chunk_overlap": chunk_overlap}
    data = (cache or DiskCache()).get_or_compute("chunks", inputs, split)
    return [TextNode.from_dict(d) for d in data]


def load_chunks(mini: bool = False, chunk_size: int = 600, chunk_overlap: int = 100,
                cache: Optional[DiskCache] = None) -> List[TextNode]:
    """Chunks de todo el corpus o del subset mini."""
    return [
        node
        for path in corpus_files(mini)
        for node in chunk_document(path.name, parse_document(path, cache), chunk_size, chunk_overlap, cache)
    ]
