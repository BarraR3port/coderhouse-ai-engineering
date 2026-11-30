from collections.abc import Callable
from typing import Any, Literal

from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.vectorstores import VectorStore
from langchain_pinecone import PineconeVectorStore

from hybrid_rag.clients import namespace_of, open_existing_index, openai_embeddings, pinecone_client
from hybrid_rag.ingest import CATEGORY_KEY, CHUNK_ID_KEY, TEXT_KEY, CorpusError, stored_chunks
from hybrid_rag.lexical import bm25_tokens
from hybrid_rag.settings import HybridSettings

SearchMode = Literal["hibrido", "semantico", "lexico"]
SEARCH_MODES: tuple[SearchMode, ...] = ("hibrido", "semantico", "lexico")
CategoryFilter = Callable[[str], Any]


def pinecone_category_filter(categoria: str) -> dict[str, dict[str, str]]:
    return {CATEGORY_KEY: {"$eq": categoria}}


class RAGSystem:
    def __init__(
        self,
        vector_store: VectorStore,
        corpus: list[Document],
        *,
        top_k: int = 5,
        fetch_k: int = 10,
        semantic_weight: float = 0.5,
        category_filter: CategoryFilter = pinecone_category_filter,
    ) -> None:
        if not corpus:
            raise CorpusError("El índice no tiene fragmentos: corré `python ingest_pinecone.py`")
        if not 0.0 <= semantic_weight <= 1.0:
            raise ValueError("semantic_weight tiene que estar entre 0 y 1")
        if fetch_k < top_k:
            raise ValueError("fetch_k no puede ser menor que top_k")
        self.vector_store = vector_store
        self.corpus = corpus
        self.top_k = top_k
        self.fetch_k = fetch_k
        self.semantic_weight = semantic_weight
        self.category_filter = category_filter
        self._lexical: dict[str | None, BM25Retriever] = {}

    @classmethod
    def from_settings(cls, settings: HybridSettings) -> "RAGSystem":
        embeddings = openai_embeddings(settings)
        index = open_existing_index(settings, pinecone_client(settings))
        store = PineconeVectorStore(
            index=index,
            embedding=embeddings,
            namespace=settings.pinecone_namespace,
            text_key=TEXT_KEY,
        )
        return cls(
            store,
            stored_chunks(namespace_of(settings, index)),
            top_k=settings.hybrid_top_k,
            fetch_k=settings.hybrid_fetch_k,
            semantic_weight=settings.hybrid_semantic_weight,
        )

    @property
    def categorias(self) -> list[str]:
        return sorted({str(doc.metadata.get(CATEGORY_KEY)) for doc in self.corpus})

    def retrieve(
        self, query: str, *, categoria: str | None = None, modo: SearchMode = "hibrido"
    ) -> list[Document]:
        query = query.strip()
        if not query:
            raise ValueError("La consulta está vacía")
        return self.retriever(categoria=categoria, modo=modo).invoke(query)[: self.top_k]

    def retriever(
        self, *, categoria: str | None = None, modo: SearchMode = "hibrido"
    ) -> BaseRetriever:
        if modo not in SEARCH_MODES:
            raise ValueError(f"modo desconocido {modo!r}; usá uno de {SEARCH_MODES}")
        if categoria is not None and categoria not in self.categorias:
            raise ValueError(f"categoría desconocida {categoria!r}; usá una de {self.categorias}")
        if modo == "semantico":
            return self.semantic_retriever(categoria)
        if modo == "lexico":
            return self.lexical_retriever(categoria)
        return EnsembleRetriever(
            retrievers=[self.semantic_retriever(categoria), self.lexical_retriever(categoria)],
            weights=[self.semantic_weight, 1.0 - self.semantic_weight],
            id_key=CHUNK_ID_KEY,
        )

    def semantic_retriever(self, categoria: str | None) -> BaseRetriever:
        search_kwargs: dict[str, Any] = {"k": self.fetch_k}
        if categoria is not None:
            search_kwargs["filter"] = self.category_filter(categoria)
        return self.vector_store.as_retriever(search_kwargs=search_kwargs)

    def lexical_retriever(self, categoria: str | None) -> BM25Retriever:
        if categoria not in self._lexical:
            documents = [
                doc
                for doc in self.corpus
                if categoria is None or doc.metadata.get(CATEGORY_KEY) == categoria
            ]
            self._lexical[categoria] = BM25Retriever.from_documents(
                documents, k=self.fetch_k, preprocess_func=bm25_tokens
            )
        return self._lexical[categoria]
