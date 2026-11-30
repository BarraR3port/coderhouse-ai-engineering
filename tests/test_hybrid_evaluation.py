import json
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from langchain_core.documents import Document

import evaluate as evaluate_script
from hybrid_rag import (
    CorpusError,
    GoldenItem,
    evaluate,
    load_golden_set,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from hybrid_rag.evaluation import format_report
from tests.hybrid_fakes import chunk

REPO = Path(__file__).resolve().parent.parent


def test_recall_at_k_is_one_when_the_expected_document_is_in_the_top_k() -> None:
    assert recall_at_k(["a.md", "b.md", "c.md"], "b.md", k=2) == 1.0
    assert recall_at_k(["a.md", "b.md", "c.md"], "c.md", k=2) == 0.0


def test_precision_at_k_counts_relevant_chunks_over_k() -> None:
    assert precision_at_k(["a.md", "b.md", "a.md", "c.md", "a.md"], "a.md", k=5) == 0.6
    assert precision_at_k(["a.md", "a.md"], "a.md", k=5) == 0.4


def test_reciprocal_rank_uses_the_first_hit() -> None:
    assert reciprocal_rank(["x.md", "a.md", "a.md"], "a.md") == 0.5
    assert reciprocal_rank(["x.md"], "a.md") == 0.0


@dataclass
class StubSystem:
    answers: dict[str, list[str]]
    top_k: int = 2
    corpus: list[Document] = field(
        default_factory=lambda: [
            chunk("a.md#000", "uno"),
            chunk("a.md#001", "dos"),
            chunk("b.md#000", "tres"),
        ]
    )
    modes: list[str] = field(default_factory=list)

    def retrieve(self, query: str, *, modo: str) -> list[Document]:
        self.modes.append(modo)
        return [chunk(chunk_id, "") for chunk_id in self.answers[query]]


def test_evaluate_averages_the_metrics_of_every_question() -> None:
    system = StubSystem(answers={"p1": ["a.md#000", "a.md#001"], "p2": ["a.md#000", "b.md#000"]})
    golden = [
        GoldenItem(pregunta="p1 ¿?", documento_id_esperado="a.md"),
        GoldenItem(pregunta="p2 ¿?", documento_id_esperado="b.md"),
    ]
    system.answers = {"p1 ¿?": system.answers["p1"], "p2 ¿?": system.answers["p2"]}

    report = evaluate(system, golden, "lexico")

    assert system.modes == ["lexico", "lexico"]
    assert report.recall == 1.0
    assert report.precision == pytest.approx((1.0 + 0.5) / 2)
    assert report.mrr == pytest.approx((1.0 + 0.5) / 2)
    assert report.precision_maxima == pytest.approx((1.0 + 0.5) / 2)
    assert "lexico" in format_report([report])


def test_evaluate_rejects_expected_documents_that_are_not_indexed() -> None:
    golden = [GoldenItem(pregunta="p1 ¿?", documento_id_esperado="z.md")]

    with pytest.raises(CorpusError, match=r"z\.md"):
        evaluate(StubSystem(answers={}), golden, "hibrido")


def test_an_invalid_golden_set_is_reported(tmp_path: Path) -> None:
    path = tmp_path / "golden.json"
    path.write_text(json.dumps([{"pregunta": "¿algo?"}]), encoding="utf-8")

    with pytest.raises(CorpusError, match="documento_id_esperado"):
        load_golden_set(path)


def test_an_empty_golden_set_is_reported(tmp_path: Path) -> None:
    path = tmp_path / "golden.json"
    path.write_text("[]", encoding="utf-8")

    with pytest.raises(CorpusError, match="vacío"):
        load_golden_set(path)


def test_the_repository_golden_set_points_to_existing_documents() -> None:
    golden = load_golden_set(REPO / "evaluacion" / "golden_set.json")

    assert len(golden) >= 5
    assert {item.documento_id_esperado for item in golden} <= {
        path.name for path in (REPO / "data").rglob("*.md")
    }


def no_pinecone(*_: object) -> None:
    raise AssertionError("se llamó a Pinecone")


@pytest.mark.parametrize(
    ("present", "missing"),
    [("OPENAI_API_KEY", "PINECONE_API_KEY"), ("PINECONE_API_KEY", "OPENAI_API_KEY")],
)
def test_evaluate_script_names_the_missing_key_before_calling_pinecone(
    present: str,
    missing: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setitem(evaluate_script.HybridSettings.model_config, "env_file", None)
    monkeypatch.setenv(present, "clave-de-prueba")
    monkeypatch.setattr("hybrid_rag.system.open_existing_index", no_pinecone)

    assert evaluate_script.main([]) == 1
    assert f"Falta {missing}" in capsys.readouterr().out
