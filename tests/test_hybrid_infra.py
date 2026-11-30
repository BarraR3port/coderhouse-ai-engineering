import pytest
from pinecone.exceptions import PineconeApiException, ServiceException

from hybrid_rag import IndexConfigError, PineconeNamespace, ensure_index
from hybrid_rag.infra import batched, is_transient
from tests.hybrid_fakes import FakeIndex, FakePinecone


def no_sleep(_: float) -> None:
    pass


def test_missing_index_is_created_serverless_with_cosine_metric() -> None:
    pc = FakePinecone()

    info = ensure_index(
        pc, name="docs", dimension=1536, cloud="aws", region="us-east-1", sleep=no_sleep
    )

    [request] = pc.created
    assert (request["name"], request["dimension"], request["metric"]) == ("docs", 1536, "cosine")
    assert (request["spec"].cloud, request["spec"].region) == ("aws", "us-east-1")
    assert info.created


def test_existing_index_is_reused_without_creating_another() -> None:
    pc = FakePinecone(existing={"docs": (1536, "cosine")})

    info = ensure_index(
        pc, name="docs", dimension=1536, cloud="aws", region="us-east-1", sleep=no_sleep
    )

    assert pc.created == []
    assert not info.created


def test_existing_index_with_another_dimension_is_rejected() -> None:
    pc = FakePinecone(existing={"docs": (768, "cosine")})

    with pytest.raises(IndexConfigError, match="dimensión 768"):
        ensure_index(
            pc, name="docs", dimension=1536, cloud="aws", region="us-east-1", sleep=no_sleep
        )


def test_existing_index_with_another_metric_is_rejected() -> None:
    pc = FakePinecone(existing={"docs": (1536, "euclidean")})

    with pytest.raises(IndexConfigError, match="euclidean"):
        ensure_index(
            pc, name="docs", dimension=1536, cloud="aws", region="us-east-1", sleep=no_sleep
        )


def test_waits_until_the_index_is_ready() -> None:
    pc = FakePinecone(ready_after=3)
    waits: list[float] = []

    ensure_index(
        pc, name="docs", dimension=8, cloud="aws", region="us-east-1", poll=2, sleep=waits.append
    )

    assert waits == [2, 2, 2]


def test_gives_up_when_the_index_never_gets_ready() -> None:
    pc = FakePinecone(ready_after=100)

    with pytest.raises(IndexConfigError, match="no quedó listo"):
        ensure_index(
            pc,
            name="docs",
            dimension=8,
            cloud="aws",
            region="us-east-1",
            timeout=4,
            poll=2,
            sleep=no_sleep,
        )


@pytest.mark.parametrize(
    ("error", "transient"),
    [
        (ServiceException(status=503, reason="unavailable"), True),
        (PineconeApiException(status=429, reason="too many requests"), True),
        (ConnectionError("reset"), True),
        (PineconeApiException(status=400, reason="bad request"), False),
        (ValueError("bug"), False),
    ],
)
def test_only_transient_errors_are_retried(error: Exception, transient: bool) -> None:
    assert is_transient(error) is transient


def test_namespace_lists_every_page_of_ids() -> None:
    index = FakeIndex(page_size=2, vectors={f"v{i}": ([0.0], {}) for i in range(5)})

    assert PineconeNamespace(index, "ns").list_ids() == {"v0", "v1", "v2", "v3", "v4"}


def test_upsert_goes_in_batches_of_one_hundred() -> None:
    index = FakeIndex()
    vectors = [(f"v{i}", [0.1], {"n": i}) for i in range(250)]

    assert PineconeNamespace(index, "ns").upsert(vectors) == 250
    assert index.upsert_batches == [100, 100, 50]
    assert index.namespace_seen == {"ns"}


def test_a_transient_upsert_failure_is_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("time.sleep", no_sleep)
    index = FakeIndex(failures_before_upsert=[ServiceException(status=503, reason="busy")])

    PineconeNamespace(index, "ns").upsert([("v1", [0.1], {})])

    assert "v1" in index.vectors


def test_a_client_error_on_upsert_is_not_retried() -> None:
    error = PineconeApiException(status=400, reason="bad vector")
    index = FakeIndex(failures_before_upsert=[error, error])

    with pytest.raises(PineconeApiException):
        PineconeNamespace(index, "ns").upsert([("v1", [0.1], {})])
    assert index.failures_before_upsert == [error]


def test_fetch_metadata_skips_ids_that_do_not_exist() -> None:
    index = FakeIndex(vectors={"a": ([0.0], {"x": 1})})

    assert PineconeNamespace(index, "ns").fetch_metadata(["a", "b"]) == {"a": {"x": 1}}


def test_vector_count_of_a_namespace_that_does_not_exist_is_zero() -> None:
    assert PineconeNamespace(FakeIndex(), "otro").vector_count() == 0


def test_batched_keeps_the_remainder() -> None:
    assert list(batched(range(5), 2)) == [[0, 1], [2, 3], [4]]
