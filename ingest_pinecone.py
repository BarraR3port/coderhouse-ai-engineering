import logging
import sys
import time

from openai import OpenAIError
from pinecone.exceptions import PineconeException
from pydantic import ValidationError

from hybrid_rag import (
    CorpusError,
    DimensionMismatchError,
    HybridSettings,
    IndexConfigError,
    build_chunks,
    sync_namespace,
    token_counter,
)
from hybrid_rag.clients import namespace_of, openai_embeddings, pinecone_client, prepare_index
from hybrid_rag.infra import PineconeNamespace
from hybrid_rag.settings import config_error_message
from llm_client import ConfigurationError

STATS_TIMEOUT_SECONDS = 60
STATS_POLL_SECONDS = 2


def main() -> int:
    try:
        settings = HybridSettings()
    except ValidationError as error:
        print(config_error_message(error))
        return 2
    try:
        chunks = build_chunks(settings, token_counter(settings.hybrid_embedding_model))
        embeddings = openai_embeddings(settings)
        pc = pinecone_client(settings)
        info = prepare_index(settings, pc)
        namespace = namespace_of(settings, pc.Index(info.name))
        report = sync_namespace(namespace, chunks, embeddings, dimension=info.dimension)
    except (
        ConfigurationError,
        CorpusError,
        IndexConfigError,
        DimensionMismatchError,
        PineconeException,
        OpenAIError,
    ) as error:
        print(error)
        return 1
    print(
        f"Índice {info.name}, namespace {settings.pinecone_namespace}: {report.total} fragmentos "
        f"({report.upserted} subidos, {report.unchanged} sin cambios, {report.deleted} borrados)"
    )
    print(f"Vectores en el namespace: {wait_for_count(namespace, report.total)}")
    return 0


def wait_for_count(namespace: PineconeNamespace, expected: int) -> int:
    # describe_index_stats is eventually consistent: right after an upsert it can lag behind.
    deadline = time.monotonic() + STATS_TIMEOUT_SECONDS
    count = namespace.vector_count()
    while count != expected and time.monotonic() < deadline:
        time.sleep(STATS_POLL_SECONDS)
        count = namespace.vector_count()
    return count


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "openai", "pinecone", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    sys.exit(main())
