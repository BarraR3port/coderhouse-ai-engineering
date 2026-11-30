import argparse
import logging
import sys

from openai import OpenAIError
from pinecone.exceptions import PineconeException
from pydantic import ValidationError

from hybrid_rag import (
    SEARCH_MODES,
    CorpusError,
    HybridSettings,
    IndexConfigError,
    RAGSystem,
    evaluate,
    load_golden_set,
)
from hybrid_rag.evaluation import format_details, format_report
from hybrid_rag.settings import config_error_message
from llm_client import ConfigurationError


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Mide Recall@k y Precision@k del recuperador contra el golden set."
    )
    parser.add_argument(
        "--detalle", action="store_true", help="muestra el resultado de cada pregunta"
    )
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    try:
        settings = HybridSettings()
        golden = load_golden_set(settings.hybrid_golden_set)
        system = RAGSystem.from_settings(settings)
        reports = [evaluate(system, golden, modo) for modo in SEARCH_MODES]
    except ValidationError as error:
        print(config_error_message(error))
        return 2
    except (
        ConfigurationError,
        CorpusError,
        IndexConfigError,
        PineconeException,
        OpenAIError,
    ) as error:
        print(error)
        return 1
    print(
        f"Golden set: {len(golden)} preguntas · {len(system.corpus)} fragmentos indexados · "
        f"k={system.top_k} · peso semántico {system.semantic_weight}\n"
    )
    print(format_report(reports))
    print(
        "\nP@k máx.: la Precision@k más alta posible, porque un documento con menos de k "
        "fragmentos no puede llenar el top-k."
    )
    if args.detalle:
        for report in reports:
            print(f"\n{format_details(report)}")
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    sys.exit(main(sys.argv[1:]))
