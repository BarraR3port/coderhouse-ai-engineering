import json
from pathlib import Path

import pytest

from hybrid_rag import (
    CorpusError,
    DimensionMismatchError,
    PineconeNamespace,
    build_chunks,
    stored_chunks,
    sync_namespace,
)
from hybrid_rag.ingest import TEXT_KEY
from tests.hybrid_fakes import CATALOG, CORPUS, FakeIndex, hybrid_settings, word_count, write_corpus
from tests.rag_fakes import DIMENSIONS, KeywordEmbeddings


class CountingEmbeddings(KeywordEmbeddings):
    def __init__(self) -> None:
        self.embedded: list[str] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.embedded.extend(texts)
        return super().embed_documents(texts)


def chunks_for(tmp_path: Path, **corpus_changes: str | None):
    corpus = {**CORPUS, **{k.replace("_", "."): v for k, v in corpus_changes.items()}}
    corpus = {name: text for name, text in corpus.items() if text is not None}
    for stale in (tmp_path / "data").glob("*.md"):
        stale.unlink()
    write_corpus(tmp_path / "data", corpus)
    return build_chunks(hybrid_settings(tmp_path), word_count)


def test_each_chunk_carries_source_section_category_and_tags(tmp_path: Path) -> None:
    write_corpus(tmp_path / "data")

    chunks = build_chunks(hybrid_settings(tmp_path), word_count)

    ttl = next(c for c in chunks if c.metadata.get("seccion") == "Tiempo de vida")
    assert ttl.id == "cache.md#000"
    assert ttl.metadata["chunk_id"] == "cache.md#000"
    assert ttl.metadata["fuente"] == "cache.md"
    assert ttl.metadata["titulo"] == "Caché"
    assert ttl.metadata["categoria"] == "datos"
    assert ttl.metadata["etiquetas"] == ["redis"]
    assert ttl.metadata["tokens"] == word_count(ttl.page_content)
    assert "CACHE-NO-TTL" in ttl.page_content


def test_metadata_has_no_null_values_because_pinecone_rejects_them(tmp_path: Path) -> None:
    write_corpus(tmp_path / "data")

    chunks = build_chunks(hybrid_settings(tmp_path), word_count)

    costos = next(c for c in chunks if c.metadata["fuente"] == "costos.md")
    assert "seccion" not in costos.metadata
    assert all(value is not None for c in chunks for value in c.metadata.values())


def test_a_document_missing_from_the_catalog_is_rejected(tmp_path: Path) -> None:
    write_corpus(tmp_path / "data", catalog={k: v for k, v in CATALOG.items() if k != "colas.md"})

    with pytest.raises(CorpusError, match=r"colas\.md"):
        build_chunks(hybrid_settings(tmp_path), word_count)


def test_a_catalog_entry_without_category_is_rejected(tmp_path: Path) -> None:
    write_corpus(tmp_path / "data", catalog={**CATALOG, "cache.md": {"etiquetas": []}})

    with pytest.raises(CorpusError, match="categoria"):
        build_chunks(hybrid_settings(tmp_path), word_count)


def test_an_empty_data_folder_is_a_corpus_error(tmp_path: Path) -> None:
    write_corpus(tmp_path / "data", corpus={})

    with pytest.raises(CorpusError):
        build_chunks(hybrid_settings(tmp_path), word_count)


def test_first_sync_uploads_every_chunk_with_its_text(tmp_path: Path) -> None:
    chunks = chunks_for(tmp_path)
    index = FakeIndex()

    report = sync_namespace(
        PineconeNamespace(index, "ns"), chunks, KeywordEmbeddings(), dimension=DIMENSIONS
    )

    assert (report.total, report.upserted, report.unchanged, report.deleted) == (4, 4, 0, 0)
    values, metadata = index.vectors["colas.md#000"]
    assert len(values) == DIMENSIONS
    assert "cola de mensajes muertos" in metadata[TEXT_KEY]
    assert metadata["categoria"] == "datos"


def test_a_second_sync_without_changes_embeds_nothing(tmp_path: Path) -> None:
    chunks = chunks_for(tmp_path)
    index = FakeIndex()
    namespace = PineconeNamespace(index, "ns")
    sync_namespace(namespace, chunks, KeywordEmbeddings(), dimension=DIMENSIONS)
    embeddings = CountingEmbeddings()

    report = sync_namespace(namespace, chunks, embeddings, dimension=DIMENSIONS)

    assert (report.upserted, report.unchanged) == (0, 4)
    assert embeddings.embedded == []


def test_only_the_changed_chunk_is_embedded_again(tmp_path: Path) -> None:
    index = FakeIndex()
    namespace = PineconeNamespace(index, "ns")
    sync_namespace(namespace, chunks_for(tmp_path), KeywordEmbeddings(), dimension=DIMENSIONS)
    embeddings = CountingEmbeddings()

    changed = chunks_for(tmp_path, costos_md="El presupuesto avisa con la alerta BUDGET-90.")
    report = sync_namespace(namespace, changed, embeddings, dimension=DIMENSIONS)

    assert report.upserted == 1
    assert embeddings.embedded == ["El presupuesto avisa con la alerta BUDGET-90."]
    assert "BUDGET-90" in index.vectors["costos.md#000"][1][TEXT_KEY]


def test_chunks_of_a_deleted_document_are_removed_from_the_index(tmp_path: Path) -> None:
    index = FakeIndex()
    namespace = PineconeNamespace(index, "ns")
    sync_namespace(namespace, chunks_for(tmp_path), KeywordEmbeddings(), dimension=DIMENSIONS)

    catalog = {k: v for k, v in CATALOG.items() if k != "colas.md"}
    write_corpus(tmp_path / "data", {k: v for k, v in CORPUS.items() if k != "colas.md"}, catalog)
    (tmp_path / "data" / "colas.md").unlink()
    report = sync_namespace(
        namespace,
        build_chunks(hybrid_settings(tmp_path), word_count),
        KeywordEmbeddings(),
        dimension=DIMENSIONS,
    )

    assert report.deleted == 1
    assert not any(vector_id.startswith("colas.md") for vector_id in index.vectors)


def test_vectors_of_the_wrong_dimension_are_never_uploaded(tmp_path: Path) -> None:
    index = FakeIndex()

    with pytest.raises(DimensionMismatchError, match="1536"):
        sync_namespace(
            PineconeNamespace(index, "ns"),
            chunks_for(tmp_path),
            KeywordEmbeddings(),
            dimension=1536,
        )
    assert index.vectors == {}


def test_stored_chunks_restore_the_text_and_integer_fields(tmp_path: Path) -> None:
    index = FakeIndex(
        vectors={
            "cache.md#001": (
                [0.0],
                {
                    TEXT_KEY: "Cuando la memoria se llena...",
                    "fragmento": 1.0,
                    "tokens": 6.0,
                    "fuente": "cache.md",
                },
            )
        }
    )

    [doc] = stored_chunks(PineconeNamespace(index, "ns"))

    assert doc.id == "cache.md#001"
    assert doc.page_content == "Cuando la memoria se llena..."
    assert doc.metadata == {"fragmento": 1, "tokens": 6, "fuente": "cache.md"}
    assert isinstance(doc.metadata["fragmento"], int)


def test_the_same_file_name_in_two_folders_is_rejected(tmp_path: Path) -> None:
    write_corpus(tmp_path / "data")
    write_corpus(tmp_path / "extra", corpus={"cache.md": "Otra caché."})
    settings = hybrid_settings(tmp_path, hybrid_data_dirs=[tmp_path / "data", tmp_path / "extra"])

    with pytest.raises(CorpusError, match=r"cache\.md"):
        build_chunks(settings, word_count)


def test_the_repository_catalog_covers_every_document_of_both_folders() -> None:
    root = Path(__file__).resolve().parent.parent / "data"
    catalog = json.loads((root / "catalogo.json").read_text(encoding="utf-8"))

    documents = {p.name for folder in (root, root / "ampliado") for p in folder.glob("*.md")}
    assert documents == set(catalog)
