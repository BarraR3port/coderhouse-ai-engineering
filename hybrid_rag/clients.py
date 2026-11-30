from typing import Any

from langchain_openai import OpenAIEmbeddings
from pinecone import Pinecone
from pydantic import SecretStr

from hybrid_rag.infra import IndexConfigError, IndexInfo, PineconeNamespace, ensure_index
from hybrid_rag.settings import HybridSettings

EMBEDDING_MAX_RETRIES = 4


def pinecone_client(settings: HybridSettings) -> Pinecone:
    return Pinecone(api_key=settings.require_pinecone_key())


def openai_embeddings(settings: HybridSettings) -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        model=settings.hybrid_embedding_model,
        api_key=SecretStr(settings.require_openai_key()),
        max_retries=EMBEDDING_MAX_RETRIES,
    )


def prepare_index(settings: HybridSettings, pc: Pinecone) -> IndexInfo:
    return ensure_index(
        pc,
        name=settings.index_name,
        dimension=settings.embedding_dimension,
        cloud=settings.pinecone_cloud,
        region=settings.pinecone_region,
    )


def open_existing_index(settings: HybridSettings, pc: Pinecone) -> Any:
    if settings.index_name not in pc.list_indexes().names():
        raise IndexConfigError(
            f"No existe el índice {settings.index_name}: corré primero `python ingest_pinecone.py`"
        )
    description = pc.describe_index(settings.index_name)
    if description.dimension != settings.embedding_dimension:
        raise IndexConfigError(
            f"El índice {settings.index_name} tiene dimensión {description.dimension}, pero "
            f"{settings.hybrid_embedding_model} genera vectores de {settings.embedding_dimension}"
        )
    return pc.Index(settings.index_name)


def namespace_of(settings: HybridSettings, index: Any) -> PineconeNamespace:
    return PineconeNamespace(index, settings.pinecone_namespace)
