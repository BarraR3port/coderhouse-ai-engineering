import argparse
import logging
import sys

from openai import OpenAIError
from pinecone.exceptions import PineconeException
from pydantic import ValidationError

from hybrid_rag import SEARCH_MODES, CorpusError, HybridSettings, IndexConfigError, RAGSystem
from hybrid_rag.settings import config_error_message
from llm_client import ConfigurationError


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Busca en la documentación indexada en Pinecone combinando BM25 y vectores."
    )
    parser.add_argument("consulta", help="pregunta o términos a buscar")
    parser.add_argument("--modo", choices=SEARCH_MODES, default="hibrido")
    parser.add_argument("--categoria", help="filtra por la categoría del catálogo de metadatos")
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    try:
        system = RAGSystem.from_settings(HybridSettings())
        documentos = system.retrieve(args.consulta, categoria=args.categoria, modo=args.modo)
    except ValidationError as error:
        print(config_error_message(error))
        return 2
    except (
        ValueError,
        ConfigurationError,
        CorpusError,
        IndexConfigError,
        PineconeException,
        OpenAIError,
    ) as error:
        print(error)
        return 1
    print(f"Top {len(documentos)} ({args.modo}) para: {args.consulta}\n")
    for posicion, doc in enumerate(documentos, start=1):
        meta = doc.metadata
        print(
            f"{posicion}. {meta['chunk_id']}  [{meta.get('categoria')}]  {meta.get('seccion', '')}"
        )
        print(f"   {doc.page_content[:160].replace(chr(10), ' ')}...")
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    sys.exit(main(sys.argv[1:]))
