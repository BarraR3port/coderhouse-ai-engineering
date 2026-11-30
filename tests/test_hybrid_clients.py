from pathlib import Path

import pytest
from pydantic import ValidationError

import ingest_pinecone
from hybrid_rag import IndexConfigError, RAGSystem
from hybrid_rag.clients import open_existing_index
from hybrid_rag.ingest import TEXT_KEY
from hybrid_rag.settings import HybridSettings, config_error_message
from tests.hybrid_fakes import FakeIndex, FakePinecone, hybrid_settings, write_corpus
from tests.rag_fakes import KeywordEmbeddings


def test_querying_an_index_that_does_not_exist_asks_to_run_the_ingest(tmp_path: Path) -> None:
    pc = FakePinecone()

    with pytest.raises(IndexConfigError, match="ingest_pinecone"):
        open_existing_index(hybrid_settings(tmp_path), pc)
    assert pc.opened == []


@pytest.mark.parametrize(("dimension", "metric"), [(768, "cosine"), (1536, "dotproduct")])
def test_querying_an_index_built_for_another_model_is_rejected(
    tmp_path: Path, dimension: int, metric: str
) -> None:
    pc = FakePinecone(existing={"nimbus-docs": (dimension, metric)})

    with pytest.raises(IndexConfigError, match=f"dimensión {dimension} y métrica {metric}"):
        open_existing_index(hybrid_settings(tmp_path), pc)
    assert pc.opened == []


def test_a_matching_index_is_opened(tmp_path: Path) -> None:
    pc = FakePinecone(existing={"nimbus-docs": (1536, "cosine")})

    assert open_existing_index(hybrid_settings(tmp_path), pc) is pc.index
    assert pc.opened == ["nimbus-docs"]


def test_from_settings_wires_pinecone_and_loads_the_bm25_corpus_from_the_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index = FakeIndex(
        vectors={
            "cache.md#000": (
                [0.0],
                {
                    TEXT_KEY: "Toda clave debe tener un TTL.",
                    "chunk_id": "cache.md#000",
                    "fuente": "cache.md",
                    "categoria": "datos",
                },
            )
        }
    )
    pc = FakePinecone(existing={"nimbus-docs": (1536, "cosine")}, index=index)
    monkeypatch.setattr("hybrid_rag.system.pinecone_client", lambda settings: pc)
    monkeypatch.setattr("hybrid_rag.system.openai_embeddings", lambda settings: KeywordEmbeddings())
    settings = hybrid_settings(tmp_path, pinecone_namespace="staging", hybrid_semantic_weight=0.3)

    system = RAGSystem.from_settings(settings)

    [hit] = system.retrieve("¿Qué TTL lleva una clave?", modo="semantico")

    assert [doc.page_content for doc in system.corpus] == ["Toda clave debe tener un TTL."]
    assert hit.page_content == "Toda clave debe tener un TTL."
    assert TEXT_KEY not in hit.metadata
    [query] = index.queries
    assert (query["namespace"], query["top_k"]) == ("staging", 4)
    assert index.namespace_seen == {"staging"}
    assert (system.top_k, system.fetch_k, system.semantic_weight) == (3, 4, 0.3)


def test_ingest_stops_on_a_missing_openai_key_before_touching_pinecone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    write_corpus(tmp_path / "data")
    settings = hybrid_settings(tmp_path, openai_api_key="")
    monkeypatch.setattr(ingest_pinecone, "HybridSettings", lambda: settings)

    def no_pinecone(_: HybridSettings) -> None:
        raise AssertionError("se llamó a Pinecone sin key de OpenAI")

    monkeypatch.setattr(ingest_pinecone, "pinecone_client", no_pinecone)

    assert ingest_pinecone.main() == 1
    assert "Falta OPENAI_API_KEY" in capsys.readouterr().out


@pytest.mark.parametrize(
    "values",
    [
        {"index_name": "pcsk_SECRETO"},
        {"pinecone_api_key": "pcsk_SECRETO", "hybrid_chunk_size": 100, "hybrid_chunk_overlap": 900},
    ],
)
def test_a_config_error_never_echoes_the_values_it_read(values: dict[str, object]) -> None:
    with pytest.raises(ValidationError) as caught:
        HybridSettings(_env_file=None, **values)

    message = config_error_message(caught.value)
    assert message.startswith("Configuración inválida")
    assert "SECRETO" not in message
    assert "input_value" not in message
