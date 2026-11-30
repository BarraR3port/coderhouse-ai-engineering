import pytest

from hybrid_rag import CorpusError
from hybrid_rag.lexical import bm25_tokens
from hybrid_rag.system import pinecone_category_filter
from tests.hybrid_fakes import chunk, keyword_system

CORPUS = [
    chunk(
        "cache.md#000", "Toda clave debe tener un TTL. Sin TTL se dispara la alerta CACHE-NO-TTL."
    ),
    chunk(
        "cache.md#001", "Cuando la memoria de Redis se llena se eliminan las claves menos usadas."
    ),
    chunk("colas.md#000", "Un mensaje que falla cinco veces pasa a la cola de mensajes muertos."),
    chunk("colas.md#001", "Cada consumidor registra las claves de idempotencia procesadas."),
    chunk("costos.md#000", "El presupuesto mensual avisa con la alerta BUDGET-80.", "finanzas"),
    chunk(
        "redes.md#000",
        "Los certificados TLS se renuevan treinta días antes de vencer.",
        "seguridad",
    ),
]


def ids(documents) -> list[str]:
    return [doc.metadata["chunk_id"] for doc in documents]


def test_hybrid_search_returns_at_most_top_k_unique_chunks() -> None:
    system = keyword_system(CORPUS, top_k=3, fetch_k=5)

    results = system.retrieve("claves de la caché y la alerta CACHE-NO-TTL")

    assert len(results) == 3
    assert len(set(ids(results))) == 3
    assert ids(results)[0] == "cache.md#000"


def test_hybrid_search_combines_both_retrievers() -> None:
    system = keyword_system(CORPUS, top_k=5, fetch_k=5)
    query = "mensajes muertos"

    semantic = set(ids(system.retrieve(query, modo="semantico")))
    lexical = set(ids(system.retrieve(query, modo="lexico")))
    hybrid = system.retriever().invoke(query)

    assert set(ids(hybrid)) == semantic | lexical


def test_a_chunk_found_by_both_retrievers_appears_once() -> None:
    system = keyword_system(CORPUS, top_k=5, fetch_k=5)

    results = system.retriever().invoke("alerta BUDGET-80 del presupuesto")

    assert ids(results).count("costos.md#000") == 1


def test_lexical_mode_matches_an_exact_code() -> None:
    system = keyword_system(CORPUS, top_k=1, fetch_k=3)

    assert ids(system.retrieve("BUDGET-80", modo="lexico")) == ["costos.md#000"]


def test_category_filter_applies_to_both_retrievers() -> None:
    system = keyword_system(CORPUS, top_k=5, fetch_k=5)

    results = system.retrieve("alerta del presupuesto y de la caché", categoria="finanzas")

    assert ids(results) == ["costos.md#000"]


def test_pinecone_category_filter_uses_the_eq_operator() -> None:
    assert pinecone_category_filter("datos") == {"categoria": {"$eq": "datos"}}


@pytest.mark.parametrize("weight", [-0.1, 1.5])
def test_semantic_weight_must_be_between_zero_and_one(weight: float) -> None:
    with pytest.raises(ValueError, match="semantic_weight"):
        keyword_system(CORPUS, semantic_weight=weight)


def test_weights_follow_the_semantic_weight() -> None:
    system = keyword_system(CORPUS, semantic_weight=0.7)

    assert system.retriever().weights == pytest.approx([0.7, 0.3])


def test_an_empty_query_is_rejected() -> None:
    with pytest.raises(ValueError, match="vacía"):
        keyword_system(CORPUS).retrieve("   ")


def test_an_unknown_category_is_rejected() -> None:
    with pytest.raises(ValueError, match="categoría desconocida"):
        keyword_system(CORPUS).retrieve("claves", categoria="legal")


def test_an_unknown_mode_is_rejected() -> None:
    with pytest.raises(ValueError, match="modo desconocido"):
        keyword_system(CORPUS).retrieve("claves", modo="magico")  # type: ignore[arg-type]


def test_an_empty_index_cannot_build_the_system() -> None:
    with pytest.raises(CorpusError, match="ingest_pinecone"):
        keyword_system([])


def test_fetch_k_cannot_be_smaller_than_top_k() -> None:
    with pytest.raises(ValueError, match="fetch_k"):
        keyword_system(CORPUS, top_k=5, fetch_k=3)


def test_bm25_tokens_ignore_case_accents_and_stopwords() -> None:
    assert bm25_tokens("¿Cuántos días se CONSERVAN los backups?") == [
        "dias",
        "conservan",
        "backups",
    ]


def test_bm25_tokens_keep_codes_whole_and_by_parts() -> None:
    assert bm25_tokens("la alerta DB-REPLICA-LAG") == [
        "alerta",
        "db-replica-lag",
        "db",
        "replica",
        "lag",
    ]
