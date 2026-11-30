from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from typing import Protocol

from langchain_core.documents import Document
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from hybrid_rag.ingest import SOURCE_KEY, CorpusError
from hybrid_rag.system import SearchMode


class GoldenItem(BaseModel):
    model_config = ConfigDict(frozen=True)

    pregunta: str = Field(min_length=3)
    documento_id_esperado: str = Field(min_length=1)


GOLDEN_SET = TypeAdapter(list[GoldenItem])


class EvaluatedSystem(Protocol):
    top_k: int
    corpus: list[Document]

    def retrieve(self, query: str, *, modo: SearchMode) -> list[Document]: ...


@dataclass(frozen=True)
class QuestionResult:
    pregunta: str
    esperado: str
    fuentes: list[str]
    recall: float
    precision: float
    reciprocal_rank: float
    precision_maxima: float


@dataclass(frozen=True)
class ModeReport:
    modo: SearchMode
    k: int
    resultados: list[QuestionResult]

    @property
    def recall(self) -> float:
        return fmean(r.recall for r in self.resultados)

    @property
    def precision(self) -> float:
        return fmean(r.precision for r in self.resultados)

    @property
    def mrr(self) -> float:
        return fmean(r.reciprocal_rank for r in self.resultados)

    @property
    def precision_maxima(self) -> float:
        return fmean(r.precision_maxima for r in self.resultados)


def load_golden_set(path: Path) -> list[GoldenItem]:
    try:
        items = GOLDEN_SET.validate_json(path.read_bytes())
    except FileNotFoundError as error:
        raise CorpusError(f"No existe el golden set {path}") from error
    except ValidationError as error:
        raise CorpusError(f"El golden set {path} es inválido:\n{error}") from error
    if not items:
        raise CorpusError(f"El golden set {path} está vacío")
    return items


def recall_at_k(fuentes: list[str], esperado: str, k: int) -> float:
    return 1.0 if esperado in fuentes[:k] else 0.0


def precision_at_k(fuentes: list[str], esperado: str, k: int) -> float:
    return sum(fuente == esperado for fuente in fuentes[:k]) / k


def reciprocal_rank(fuentes: list[str], esperado: str) -> float:
    for position, fuente in enumerate(fuentes, start=1):
        if fuente == esperado:
            return 1.0 / position
    return 0.0


def evaluate(system: EvaluatedSystem, golden: list[GoldenItem], modo: SearchMode) -> ModeReport:
    k = system.top_k
    chunks_per_source = Counter(str(doc.metadata[SOURCE_KEY]) for doc in system.corpus)
    unknown = sorted({item.documento_id_esperado for item in golden} - chunks_per_source.keys())
    if unknown:
        raise CorpusError(f"El golden set espera documentos que no están indexados: {unknown}")
    resultados = []
    for item in golden:
        fuentes = [
            str(doc.metadata[SOURCE_KEY]) for doc in system.retrieve(item.pregunta, modo=modo)
        ]
        esperado = item.documento_id_esperado
        resultados.append(
            QuestionResult(
                pregunta=item.pregunta,
                esperado=esperado,
                fuentes=fuentes,
                recall=recall_at_k(fuentes, esperado, k),
                precision=precision_at_k(fuentes, esperado, k),
                reciprocal_rank=reciprocal_rank(fuentes, esperado),
                precision_maxima=min(chunks_per_source[esperado], k) / k,
            )
        )
    return ModeReport(modo=modo, k=k, resultados=resultados)


def format_report(reports: list[ModeReport]) -> str:
    k = reports[0].k
    lines = [
        f"{'modo':<10} {f'Recall@{k}':>9} {f'Precision@{k}':>12} {'MRR':>6} {'P@k máx.':>9}",
        "-" * 50,
    ]
    lines += [
        f"{r.modo:<10} {r.recall:>9.2f} {r.precision:>12.2f} {r.mrr:>6.2f} "
        f"{r.precision_maxima:>9.2f}"
        for r in reports
    ]
    return "\n".join(lines)


def format_details(report: ModeReport) -> str:
    lines = [f"Detalle del modo {report.modo}:"]
    for r in report.resultados:
        marca = "✓" if r.recall else "✗"
        lines.append(
            f"  {marca} R={r.recall:.0f} P={r.precision:.2f} RR={r.reciprocal_rank:.2f}  "
            f"{r.pregunta}\n      esperado: {r.esperado}  recuperados: {', '.join(r.fuentes)}"
        )
    return "\n".join(lines)
