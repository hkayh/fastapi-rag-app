from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from pathlib import Path
class Settings(BaseSettings):
    PROJECT_NAME: str = "Document Assistant"
    OPENAI_API_KEY: SecretStr
    base_url: SecretStr
    OPENAI_MODEL: str = "openai/gpt-oss-120b"
    OPENAI_TIMEOUT_SECONDS: float = 30.0
    model_config = SettingsConfigDict(
        env_file=Path(__file__).resolve().parents[3] / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
