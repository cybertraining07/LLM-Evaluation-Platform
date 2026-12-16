from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized application configuration."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "EvalForge"
    app_env: str = "development"
    api_host: str = "127.0.0.1"
    api_port: int = 8000

    ollama_base_url: str = "http://localhost:11434"
    ollama_timeout: float = 180.0

    database_url: str = "sqlite:///./data/database/evalforge.db"

    default_temperature: float = 0.0
    default_max_tokens: int = 512
    default_repeat_count: int = 3
    default_warmup_count: int = 1


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
