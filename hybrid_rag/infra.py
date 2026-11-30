from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import Any, Protocol, TypeVar

from pinecone import ServerlessSpec
from pinecone.exceptions import PineconeApiException, PineconeProtocolError, ServiceException
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)
from urllib3.exceptions import HTTPError

logger = logging.getLogger(__name__)

METRIC = "cosine"
UPSERT_BATCH_SIZE = 100
FETCH_BATCH_SIZE = 100
DELETE_BATCH_SIZE = 1000
READY_TIMEOUT_SECONDS = 180.0
READY_POLL_SECONDS = 2.0

Metadata = dict[str, Any]
VectorRecord = tuple[str, list[float], Metadata]
T = TypeVar("T")


class IndexConfigError(RuntimeError):
    pass


class PineconeIndex(Protocol):
    def list(self, *, namespace: str) -> Iterable[list[str]]: ...
    def fetch(self, ids: list[str], namespace: str) -> Any: ...
    def upsert(self, vectors: list[VectorRecord], **kwargs: Any) -> Any: ...
    def delete(self, ids: list[str], namespace: str) -> Any: ...
    def describe_index_stats(self) -> Any: ...


class PineconeClient(Protocol):
    def list_indexes(self) -> Any: ...
    def describe_index(self, name: str) -> Any: ...
    def create_index(self, **kwargs: Any) -> Any: ...
    def Index(self, name: str) -> PineconeIndex: ...


@dataclass(frozen=True)
class IndexInfo:
    name: str
    dimension: int
    metric: str
    created: bool


def is_transient(error: BaseException) -> bool:
    if isinstance(error, ServiceException | PineconeProtocolError | HTTPError | ConnectionError):
        return True
    return isinstance(error, PineconeApiException) and getattr(error, "status", None) == 429


pinecone_retry = retry(
    retry=retry_if_exception(is_transient),
    stop=stop_after_attempt(4),
    wait=wait_exponential_jitter(initial=1, max=20),
    reraise=True,
)


def ensure_index(
    pc: PineconeClient,
    *,
    name: str,
    dimension: int,
    cloud: str,
    region: str,
    timeout: float = READY_TIMEOUT_SECONDS,
    poll: float = READY_POLL_SECONDS,
    sleep: Callable[[float], None] = time.sleep,
) -> IndexInfo:
    created = name not in pc.list_indexes().names()
    if created:
        logger.info(
            "Creando el índice serverless %s (%s/%s, dim %d)", name, cloud, region, dimension
        )
        pc.create_index(
            name=name,
            dimension=dimension,
            metric=METRIC,
            spec=ServerlessSpec(cloud=cloud, region=region),
        )
    check_index_matches(
        name, wait_until_ready(pc, name, timeout=timeout, poll=poll, sleep=sleep), dimension
    )
    return IndexInfo(name=name, dimension=dimension, metric=METRIC, created=created)


def open_index(pc: PineconeClient, *, name: str, dimension: int) -> PineconeIndex:
    if name not in pc.list_indexes().names():
        raise IndexConfigError(
            f"No existe el índice {name}: corré primero `python ingest_pinecone.py`"
        )
    check_index_matches(name, pc.describe_index(name), dimension)
    return pc.Index(name)


def check_index_matches(name: str, description: Any, dimension: int) -> None:
    if description.dimension != dimension or description.metric != METRIC:
        raise IndexConfigError(
            f"El índice {name} existe con dimensión {description.dimension} y métrica "
            f"{description.metric}, pero el modelo de embeddings necesita dimensión {dimension} "
            f"y métrica {METRIC}. Usá otro INDEX_NAME o borrá el índice desde la consola "
            "de Pinecone."
        )


def wait_until_ready(
    pc: PineconeClient, name: str, *, timeout: float, poll: float, sleep: Callable[[float], None]
) -> Any:
    waited = 0.0
    while True:
        description = pc.describe_index(name)
        if description.status.ready:
            return description
        if waited >= timeout:
            raise IndexConfigError(f"El índice {name} no quedó listo después de {timeout:.0f} s")
        sleep(poll)
        waited += poll


def batched(items: Iterable[T], size: int) -> Iterator[list[T]]:
    batch: list[T] = []
    for item in items:
        batch.append(item)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


class PineconeNamespace:
    def __init__(self, index: PineconeIndex, namespace: str) -> None:
        self.index = index
        self.namespace = namespace

    def list_ids(self) -> set[str]:
        return {
            vector_id for page in self.index.list(namespace=self.namespace) for vector_id in page
        }

    def fetch_metadata(self, ids: Iterable[str]) -> dict[str, Metadata]:
        metadata: dict[str, Metadata] = {}
        for batch in batched(sorted(ids), FETCH_BATCH_SIZE):
            response = self._fetch(batch)
            metadata.update(
                {
                    vector_id: dict(vector.metadata or {})
                    for vector_id, vector in response.vectors.items()
                }
            )
        return metadata

    def upsert(self, vectors: list[VectorRecord]) -> int:
        for batch in batched(vectors, UPSERT_BATCH_SIZE):
            self._upsert(batch)
        return len(vectors)

    def delete(self, ids: Iterable[str]) -> int:
        deleted = 0
        for batch in batched(sorted(ids), DELETE_BATCH_SIZE):
            self._delete(batch)
            deleted += len(batch)
        return deleted

    def vector_count(self) -> int:
        stats = self.index.describe_index_stats()
        summary = stats.namespaces.get(self.namespace)
        return summary.vector_count if summary is not None else 0

    @pinecone_retry
    def _fetch(self, ids: list[str]) -> Any:
        return self.index.fetch(ids=ids, namespace=self.namespace)

    @pinecone_retry
    def _upsert(self, batch: list[VectorRecord]) -> None:
        self.index.upsert(vectors=batch, namespace=self.namespace, show_progress=False)

    @pinecone_retry
    def _delete(self, ids: list[str]) -> None:
        self.index.delete(ids=ids, namespace=self.namespace)
