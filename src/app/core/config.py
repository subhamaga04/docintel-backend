from functools import lru_cache
from typing import Literal

from pydantic import Field, HttpUrl, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "docintel-backend"
    app_env: Literal["development", "staging", "production", "test"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # Gemini API configuration (fail fast if missing or empty)
    gemini_api_key: SecretStr = Field(..., min_length=10)
    gemini_model: str = Field(default="gemini-3.5-flash-lite", min_length=1)
    gemini_base_url: HttpUrl = Field(default="https://generativelanguage.googleapis.com/v1beta")

    # HTTP connection pool & granular timeouts
    http_connect_timeout_s: float = Field(default=5.0, gt=0.0, le=30.0)
    http_read_timeout_s: float = Field(default=30.0, gt=0.0, le=120.0)
    http_max_connections: int = Field(default=20, ge=1, le=200)
    http_max_keepalive_connections: int = Field(default=10, ge=1, le=100)

    llm_retry_max_attempts: int = Field(default=3, ge=1, le=5)
    llm_retry_min_wait_s: float = Field(default=0.5, ge=0.0, le=10.0)
    llm_retry_max_wait_s: float = Field(default=8.0, ge=0.0, le=30.0)
    llm_retry_jitter_s: float = Field(default=0.5, ge=0.0, le=5.0)

    database_url: SecretStr | None = None
    db_echo: bool = False
    db_pool_size: int = Field(default=5, ge=1, le=50)
    db_max_overflow: int = Field(default=10, ge=0, le=50)
    db_pool_timeout_s: float = Field(default=10.0, gt=0, le=60.0)
    db_pool_recycle_s: int = Field(default=300, ge=30, le=3600)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached settings loader so .env is parsed once per process."""
    return Settings()
