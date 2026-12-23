"""Application settings loaded from environment variables via pydantic-settings."""

from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr, ValidationInfo, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from rag_app.core.context_budget import max_document_content_chars

_REPO_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_DATABASE_PATH = _REPO_ROOT / "documents.db"
DEFAULT_DATABASE_URL = f"sqlite:///{DEFAULT_DATABASE_PATH}"

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
Environment = Literal["development", "production", "test"]
DEFAULT_MODEL_CONTEXT_WINDOW_TOKENS = 128_000


class Settings(BaseSettings):
    """Runtime configuration; values are read from the repo-root .env file."""

    PROJECT_NAME: str = "Document Assistant"
    ENVIRONMENT: Environment = "development"
    API_KEY: SecretStr | None = None
    CORS_ORIGINS: list[str] = Field(default_factory=list)
    OPENAI_API_KEY: SecretStr
    BASE_URL: SecretStr = Field(validation_alias=AliasChoices("BASE_URL", "base_url"))
    OPENAI_MODEL: str = "openrouter/free"
    OPENAI_TIMEOUT_SECONDS: float = 30.0
    MODEL_CONTEXT_WINDOW_TOKENS: int = Field(
        default=DEFAULT_MODEL_CONTEXT_WINDOW_TOKENS, gt=0
    )
    LOG_LEVEL: LogLevel = "INFO"
    DATABASE_URL: str = DEFAULT_DATABASE_URL
    HOST: str = "0.0.0.0"  # nosec B104 - intentional default bind for container/reverse-proxy
    PORT: int = 8000

    model_config = SettingsConfigDict(
        # parents[3] resolves to the repository root where .env lives
        env_file=_REPO_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    @field_validator("API_KEY", "OPENAI_API_KEY", "BASE_URL")
    @classmethod
    def _reject_blank_secrets(
        cls, value: SecretStr | None, info: ValidationInfo
    ) -> SecretStr | None:
        if value is None:
            return None
        if not value.get_secret_value().strip():
            raise ValueError(f"{info.field_name} must not be empty")
        return value

    @field_validator("LOG_LEVEL", mode="before")
    @classmethod
    def _normalize_log_level(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().upper()
        return value

    @field_validator("ENVIRONMENT", mode="before")
    @classmethod
    def _normalize_environment(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("MODEL_CONTEXT_WINDOW_TOKENS")
    @classmethod
    def _require_document_capacity(cls, value: int) -> int:
        """Reject context windows too small to hold any document content.

        ``max_document_content_chars`` returns zero when the fixed prompt
        overhead already exhausts the window, meaning document ingestion
        would be impossible at runtime. A positive-but-tiny window is
        therefore an invalid configuration even though it satisfies ``gt=0``.
        """
        if max_document_content_chars(value) <= 0:
            raise ValueError(
                "MODEL_CONTEXT_WINDOW_TOKENS is too small to store any "
                "document content; increase it or reduce the fixed prompt "
                "budget."
            )
        return value


# OPENAI_API_KEY and BASE_URL are required fields populated from env/.env.
settings = Settings()  # type: ignore[call-arg]
