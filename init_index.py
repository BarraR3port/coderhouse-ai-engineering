import logging
import sys

from pinecone.exceptions import PineconeException
from pydantic import ValidationError

from hybrid_rag import HybridSettings, IndexConfigError
from hybrid_rag.clients import pinecone_client, prepare_index
from llm_client import ConfigurationError


def main() -> int:
    try:
        settings = HybridSettings()
        info = prepare_index(settings, pinecone_client(settings))
    except ValidationError as error:
        print(f"Configuración inválida en el .env:\n{error}")
        return 2
    except (ConfigurationError, IndexConfigError, PineconeException) as error:
        print(error)
        return 1
    estado = "creado" if info.created else "ya existía"
    print(
        f"Índice {info.name} {estado}: serverless {settings.pinecone_cloud}/"
        f"{settings.pinecone_region}, dimensión {info.dimension}, métrica {info.metric}"
    )
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    sys.exit(main())
