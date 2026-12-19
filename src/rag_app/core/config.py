"""Application settings loaded from environment variables via pydantic-settings."""

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from pathlib import Path


class Settings(BaseSettings):
    """Runtime configuration; values are read from the repo-root .env file."""

    PROJECT_NAME: str = "Document Assistant"
    API_KEY: SecretStr | None = None
    CORS_ORIGINS: list[str] = []
    OPENAI_API_KEY: SecretStr | None = None
    base_url: SecretStr
    OPENAI_MODEL: str = "openrouter/free"
    OPENAI_TIMEOUT_SECONDS: float = 30.0
    model_config = SettingsConfigDict(
        # parents[3] resolves to the repository root where .env lives
        env_file=Path(__file__).resolve().parents[3] / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
