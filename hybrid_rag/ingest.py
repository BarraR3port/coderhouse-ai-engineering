import hashlib
import json
import logging
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict

import tiktoken
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from hybrid_rag.infra import Metadata, PineconeNamespace
from hybrid_rag.settings import HybridSettings
from rag.ingest import IngestError, load_documents, split_documents

logger = logging.getLogger(__name__)

TEXT_KEY = "text"
HASH_KEY = "hash"
CHUNK_ID_KEY = "chunk_id"
SOURCE_KEY = "fuente"
CATEGORY_KEY = "categoria"
INTEGER_KEYS = ("fragmento", "tokens")

TokenCounter = Callable[[str], int]


class CorpusError(RuntimeError):
    pass


class DimensionMismatchError(RuntimeError):
    pass


class CatalogEntry(BaseModel):
    model_config = ConfigDict(frozen=True)

    categoria: str = Field(min_length=1)
    etiquetas: list[str] = Field(default_factory=list)


class ChunkMetadata(TypedDict, total=False):
    chunk_id: str
    fuente: str
    titulo: str
    seccion: str
    fragmento: int
    categoria: str
    etiquetas: list[str]
    tokens: int
    hash: str


@dataclass(frozen=True)
class SyncReport:
    total: int
    upserted: int
    unchanged: int
    deleted: int


CATALOG = TypeAdapter(dict[str, CatalogEntry])


def token_counter(embedding_model: str) -> TokenCounter:
    encoding = tiktoken.encoding_for_model(embedding_model)
    return lambda text: len(encoding.encode(text))


def load_catalog(path: Path) -> dict[str, CatalogEntry]:
    try:
        return CATALOG.validate_json(path.read_bytes())
    except FileNotFoundError as error:
        raise CorpusError(f"No existe el catálogo de metadatos {path}") from error
    except ValidationError as error:
        raise CorpusError(f"El catálogo {path} es inválido:\n{error}") from error


def build_chunks(settings: HybridSettings, count_tokens: TokenCounter) -> list[Document]:
    documents = load_corpus(settings.hybrid_data_dirs)
    catalog = load_catalog(settings.hybrid_catalog)
    uncataloged = sorted({d.metadata["archivo"] for d in documents} - catalog.keys())
    if uncataloged:
        raise CorpusError(
            f"Faltan en {settings.hybrid_catalog.name} la categoría y etiquetas de: "
            f"{', '.join(uncataloged)}"
        )
    chunks = split_documents(
        documents,
        chunk_size=settings.hybrid_chunk_size,
        chunk_overlap=settings.hybrid_chunk_overlap,
        length_function=count_tokens,
    )
    for chunk in chunks:
        chunk.metadata = chunk_metadata(
            chunk, catalog, count_tokens, settings.hybrid_embedding_model
        )
    return chunks


def load_corpus(data_dirs: list[Path]) -> list[Document]:
    try:
        documents = [doc for data_dir in data_dirs for doc in load_documents(data_dir)]
    except IngestError as error:
        raise CorpusError(str(error)) from error
    names = Counter(doc.metadata["archivo"] for doc in documents)
    repeated = sorted(name for name, count in names.items() if count > 1)
    if repeated:
        raise CorpusError(
            f"Hay archivos con el mismo nombre en distintas carpetas: {', '.join(repeated)}; "
            "el nombre identifica a la fuente, así que tiene que ser único"
        )
    return documents


def chunk_metadata(
    chunk: Document,
    catalog: dict[str, CatalogEntry],
    count_tokens: TokenCounter,
    embedding_model: str,
) -> ChunkMetadata:
    source = chunk.metadata["archivo"]
    entry = catalog[source]
    metadata: ChunkMetadata = {
        "chunk_id": str(chunk.id),
        "fuente": source,
        "fragmento": chunk.metadata["fragmento"],
        "categoria": entry.categoria,
        "etiquetas": list(entry.etiquetas),
        "tokens": count_tokens(chunk.page_content),
    }
    # Pinecone rejects null metadata values, so headers are only set when present.
    for header in ("titulo", "seccion"):
        if chunk.metadata.get(header):
            metadata[header] = chunk.metadata[header]
    metadata["hash"] = content_hash(embedding_model, chunk.page_content, metadata)
    return metadata


def content_hash(embedding_model: str, text: str, metadata: ChunkMetadata) -> str:
    payload = json.dumps(
        {"modelo": embedding_model, "texto": text, "metadata": metadata},
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def sync_namespace(
    namespace: PineconeNamespace,
    chunks: list[Document],
    embeddings: Embeddings,
    *,
    dimension: int,
) -> SyncReport:
    wanted = {str(chunk.id): chunk for chunk in chunks}
    stored_ids = namespace.list_ids()
    stored = namespace.fetch_metadata(stored_ids & wanted.keys())
    pending = [
        chunk
        for chunk_id, chunk in wanted.items()
        if stored.get(chunk_id, {}).get(HASH_KEY) != chunk.metadata[HASH_KEY]
    ]
    if pending:
        vectors = embeddings.embed_documents([chunk.page_content for chunk in pending])
        wrong_sizes = {len(vector) for vector in vectors} - {dimension}
        if wrong_sizes:
            raise DimensionMismatchError(
                f"El modelo de embeddings devolvió vectores de dimensión {sorted(wrong_sizes)}, "
                f"pero el índice espera {dimension}"
            )
        namespace.upsert(
            [
                (str(chunk.id), vector, {**chunk.metadata, TEXT_KEY: chunk.page_content})
                for chunk, vector in zip(pending, vectors, strict=True)
            ]
        )
    deleted = namespace.delete(stored_ids - wanted.keys())
    return SyncReport(
        total=len(wanted),
        upserted=len(pending),
        unchanged=len(wanted) - len(pending),
        deleted=deleted,
    )


def stored_chunks(namespace: PineconeNamespace) -> list[Document]:
    stored = namespace.fetch_metadata(namespace.list_ids())
    return [as_document(chunk_id, metadata) for chunk_id, metadata in sorted(stored.items())]


def as_document(chunk_id: str, metadata: Metadata) -> Document:
    fields: dict[str, Any] = dict(metadata)
    text = fields.pop(TEXT_KEY, "")
    # Pinecone stores every number as a float64, so integer fields come back as 3.0.
    for key in INTEGER_KEYS:
        if isinstance(fields.get(key), float):
            fields[key] = int(fields[key])
    return Document(id=chunk_id, page_content=text, metadata=fields)
