from pathlib import Path
from typing import Self

from pydantic import Field, SecretStr, ValidationError, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from llm_client.errors import ConfigurationError
from llm_client.settings import PROJECT_ROOT

OPENAI_EMBEDDING_DIMENSIONS = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
}


def from_project_root(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def config_error_message(error: ValidationError) -> str:
    problems = [
        f"- {'.'.join(str(part) for part in problem['loc']) or 'configuración'}: {problem['msg']}"
        for problem in error.errors(include_input=False, include_url=False)
    ]
    return "Configuración inválida en el .env:\n" + "\n".join(problems)


class HybridSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    pinecone_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    index_name: str = Field(default="nimbus-docs", pattern=r"^[a-z0-9][a-z0-9-]{0,44}$")
    pinecone_namespace: str = Field(default="docs-nimbus", min_length=1)
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"

    hybrid_data_dirs: list[Path] = Field(
        default=[PROJECT_ROOT / "data", PROJECT_ROOT / "data" / "ampliado"], min_length=1
    )
    hybrid_catalog: Path = PROJECT_ROOT / "data" / "catalogo.json"
    hybrid_golden_set: Path = PROJECT_ROOT / "evaluacion" / "golden_set.json"
    hybrid_embedding_model: str = "text-embedding-3-small"
    hybrid_chunk_size: int = Field(
        default=500, ge=100, le=8000, description="tokens del modelo de embeddings por fragmento"
    )
    hybrid_chunk_overlap: int = Field(default=50, ge=0)
    hybrid_top_k: int = Field(default=5, ge=1, le=20)
    hybrid_fetch_k: int = Field(
        default=10, ge=1, le=50, description="candidatos que aporta cada buscador antes de fusionar"
    )
    hybrid_semantic_weight: float = Field(
        default=0.5, ge=0.0, le=1.0, description="peso de la búsqueda vectorial en la fusión RRF"
    )

    @field_validator("pinecone_api_key", "openai_api_key", mode="before")
    @classmethod
    def blank_key_means_missing(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("hybrid_catalog", "hybrid_golden_set")
    @classmethod
    def relative_to_the_project(cls, path: Path) -> Path:
        return from_project_root(path)

    @field_validator("hybrid_data_dirs")
    @classmethod
    def dirs_relative_to_the_project(cls, paths: list[Path]) -> list[Path]:
        return [from_project_root(path) for path in paths]

    @field_validator("hybrid_embedding_model")
    @classmethod
    def known_embedding_model(cls, model: str) -> str:
        if model not in OPENAI_EMBEDDING_DIMENSIONS:
            raise ValueError(
                f"modelo de embeddings no soportado; usá uno de {OPENAI_EMBEDDING_DIMENSIONS}"
            )
        return model

    @model_validator(mode="after")
    def coherent_sizes(self) -> Self:
        if self.hybrid_chunk_overlap >= self.hybrid_chunk_size:
            raise ValueError("HYBRID_CHUNK_OVERLAP tiene que ser menor que HYBRID_CHUNK_SIZE")
        if self.hybrid_fetch_k < self.hybrid_top_k:
            raise ValueError("HYBRID_FETCH_K no puede ser menor que HYBRID_TOP_K")
        return self

    @property
    def embedding_dimension(self) -> int:
        return OPENAI_EMBEDDING_DIMENSIONS[self.hybrid_embedding_model]

    def require_pinecone_key(self) -> str:
        if self.pinecone_api_key is None:
            raise ConfigurationError(
                "Falta PINECONE_API_KEY: copiá .env.example a .env y completala"
            )
        return self.pinecone_api_key.get_secret_value()

    def require_openai_key(self) -> str:
        if self.openai_api_key is None:
            raise ConfigurationError(
                "Falta OPENAI_API_KEY (se usa para los embeddings): copiá .env.example a .env "
                "y completala"
            )
        return self.openai_api_key.get_secret_value()
