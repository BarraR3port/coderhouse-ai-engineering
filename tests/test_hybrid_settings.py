from pathlib import Path

import pytest
from pydantic import ValidationError

from hybrid_rag import HybridSettings
from llm_client import ConfigurationError
from llm_client.settings import PROJECT_ROOT


def make(**values) -> HybridSettings:
    return HybridSettings(_env_file=None, **values)


def test_defaults_match_text_embedding_3_small() -> None:
    settings = make()

    assert settings.hybrid_embedding_model == "text-embedding-3-small"
    assert settings.embedding_dimension == 1536
    assert settings.hybrid_top_k == 5
    assert settings.hybrid_data_dirs == [PROJECT_ROOT / "data", PROJECT_ROOT / "data" / "ampliado"]


def test_index_name_and_namespace_come_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("INDEX_NAME", "mi-indice")
    monkeypatch.setenv("PINECONE_NAMESPACE", "prod")

    settings = make()

    assert (settings.index_name, settings.pinecone_namespace) == ("mi-indice", "prod")


def test_relative_paths_are_resolved_from_the_project_root() -> None:
    assert make(hybrid_data_dirs=[Path("otra")]).hybrid_data_dirs == [PROJECT_ROOT / "otra"]


def test_data_dirs_can_be_set_as_a_json_list(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HYBRID_DATA_DIRS", '["data", "/tmp/extra"]')

    assert make().hybrid_data_dirs == [PROJECT_ROOT / "data", Path("/tmp/extra")]


@pytest.mark.parametrize("name", ["Mayusculas", "con_guion_bajo", "-empieza-con-guion"])
def test_index_names_follow_pinecone_rules(name: str) -> None:
    with pytest.raises(ValidationError):
        make(index_name=name)


def test_unknown_embedding_models_are_rejected() -> None:
    with pytest.raises(ValidationError, match="no soportado"):
        make(hybrid_embedding_model="text-embedding-ada-002")


def test_overlap_must_be_smaller_than_the_chunk() -> None:
    with pytest.raises(ValidationError, match="HYBRID_CHUNK_OVERLAP"):
        make(hybrid_chunk_size=100, hybrid_chunk_overlap=100)


def test_fetch_k_cannot_be_smaller_than_top_k() -> None:
    with pytest.raises(ValidationError, match="HYBRID_FETCH_K"):
        make(hybrid_top_k=5, hybrid_fetch_k=4)


def test_blank_keys_count_as_missing() -> None:
    settings = make(pinecone_api_key="  ", openai_api_key="")

    with pytest.raises(ConfigurationError, match="PINECONE_API_KEY"):
        settings.require_pinecone_key()
    with pytest.raises(ConfigurationError, match="OPENAI_API_KEY"):
        settings.require_openai_key()


def test_keys_are_hidden_when_printed() -> None:
    settings = make(pinecone_api_key="pc-secreto", openai_api_key="sk-secreto")

    assert "secreto" not in repr(settings)
    assert settings.require_pinecone_key() == "pc-secreto"
