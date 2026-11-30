from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore

from hybrid_rag import HybridSettings, RAGSystem
from tests.rag_fakes import KeywordEmbeddings

CORPUS = {
    "cache.md": """# Caché

## Tiempo de vida

Toda clave debe tener un TTL. Una clave sin TTL dispara la alerta CACHE-NO-TTL.

## Desalojo

Cuando la memoria de Redis se llena, se eliminan las claves menos usadas.
""",
    "colas.md": """# Colas

## Reintentos

Un mensaje que falla cinco veces pasa a la cola de mensajes muertos.
""",
    "costos.md": "Cada equipo tiene un presupuesto mensual y recibe la alerta BUDGET-80.",
}

CATALOG = {
    "cache.md": {"categoria": "datos", "etiquetas": ["redis"]},
    "colas.md": {"categoria": "datos", "etiquetas": ["colas"]},
    "costos.md": {"categoria": "finanzas", "etiquetas": []},
}


def write_corpus(
    data_dir: Path,
    corpus: dict[str, str] | None = None,
    catalog: dict[str, Any] | None = None,
) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    for name, text in (CORPUS if corpus is None else corpus).items():
        (data_dir / name).write_text(text, encoding="utf-8")
    (data_dir / "catalogo.json").write_text(
        json.dumps(CATALOG if catalog is None else catalog), encoding="utf-8"
    )


def hybrid_settings(tmp_path: Path, **overrides: Any) -> HybridSettings:
    values: dict[str, Any] = {
        "pinecone_api_key": "pc-test",
        "openai_api_key": "sk-test",
        "hybrid_data_dirs": [tmp_path / "data"],
        "hybrid_catalog": tmp_path / "data" / "catalogo.json",
        "hybrid_golden_set": tmp_path / "golden.json",
        "hybrid_chunk_size": 100,
        "hybrid_chunk_overlap": 10,
        "hybrid_top_k": 3,
        "hybrid_fetch_k": 4,
    }
    return HybridSettings(_env_file=None, **(values | overrides))


def no_pinecone(*_: object) -> None:
    raise AssertionError("se llamó a Pinecone")


def word_count(text: str) -> int:
    return len(text.split())


@dataclass
class FakeIndex:
    page_size: int = 2
    vectors: dict[str, tuple[list[float], dict[str, Any]]] = field(default_factory=dict)
    namespace_seen: set[str | None] = field(default_factory=set)
    upsert_batches: list[int] = field(default_factory=list)
    fetch_batches: list[int] = field(default_factory=list)
    failures_before_upsert: list[Exception] = field(default_factory=list)
    queries: list[dict[str, Any]] = field(default_factory=list)
    config: Any = field(
        default_factory=lambda: SimpleNamespace(host="fake.pinecone.io", api_key="pc-test")
    )

    def list(self, namespace: str):
        self.namespace_seen.add(namespace)
        ids = sorted(self.vectors)
        for start in range(0, len(ids), self.page_size):
            yield ids[start : start + self.page_size]

    def fetch(self, ids: list[str], namespace: str) -> Any:
        self.namespace_seen.add(namespace)
        self.fetch_batches.append(len(ids))
        return SimpleNamespace(
            vectors={
                vector_id: SimpleNamespace(metadata=dict(self.vectors[vector_id][1]))
                for vector_id in ids
                if vector_id in self.vectors
            }
        )

    def upsert(self, vectors: list[tuple[str, list[float], dict[str, Any]]], **kwargs: Any) -> None:
        self.namespace_seen.add(kwargs["namespace"])
        if self.failures_before_upsert:
            raise self.failures_before_upsert.pop(0)
        self.upsert_batches.append(len(vectors))
        for vector_id, values, metadata in vectors:
            self.vectors[vector_id] = (values, dict(metadata))

    def delete(self, ids: list[str], namespace: str) -> None:
        self.namespace_seen.add(namespace)
        for vector_id in ids:
            self.vectors.pop(vector_id, None)

    def query(self, **kwargs: Any) -> dict[str, Any]:
        self.queries.append(kwargs)
        return {
            "matches": [
                {"id": vector_id, "score": 0.9, "metadata": dict(metadata)}
                for vector_id, (_, metadata) in sorted(self.vectors.items())[: kwargs["top_k"]]
            ]
        }

    def describe_index_stats(self) -> Any:
        return SimpleNamespace(namespaces={"ns": SimpleNamespace(vector_count=len(self.vectors))})


@dataclass
class FakePinecone:
    existing: dict[str, tuple[int, str]] = field(default_factory=dict)
    ready_after: int = 0
    created: list[dict[str, Any]] = field(default_factory=list)
    describe_calls: int = 0
    index: FakeIndex = field(default_factory=FakeIndex)
    opened: list[str] = field(default_factory=list)

    def Index(self, name: str) -> FakeIndex:
        self.opened.append(name)
        return self.index

    def list_indexes(self) -> Any:
        return SimpleNamespace(names=lambda: list(self.existing))

    def create_index(self, **kwargs: Any) -> None:
        self.created.append(kwargs)
        self.existing[kwargs["name"]] = (kwargs["dimension"], kwargs["metric"])

    def describe_index(self, name: str) -> Any:
        self.describe_calls += 1
        dimension, metric = self.existing[name]
        return SimpleNamespace(
            dimension=dimension,
            metric=metric,
            status=SimpleNamespace(ready=self.describe_calls > self.ready_after),
        )


def chunk(chunk_id: str, text: str, categoria: str = "datos") -> Document:
    fuente = chunk_id.split("#")[0]
    return Document(
        id=chunk_id,
        page_content=text,
        metadata={"chunk_id": chunk_id, "fuente": fuente, "categoria": categoria},
    )


def keyword_system(corpus: list[Document], **kwargs: Any) -> RAGSystem:
    store = InMemoryVectorStore(KeywordEmbeddings())
    store.add_documents(corpus, ids=[str(doc.id) for doc in corpus])
    return RAGSystem(
        store,
        corpus,
        category_filter=lambda categoria: lambda doc: doc.metadata["categoria"] == categoria,
        **kwargs,
    )
