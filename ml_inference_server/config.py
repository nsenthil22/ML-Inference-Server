from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
        protected_namespaces=("settings_",),
    )

    host: str = "127.0.0.1"
    port: int = 8000

    model_backend: str = Field(default="auto", alias="MODEL_BACKEND")
    model_name: str = Field(
        default="distilbert-base-uncased-finetuned-sst-2-english",
        alias="MODEL_NAME",
    )

    max_batch_size: int = Field(default=8, alias="MAX_BATCH_SIZE", ge=1, le=256)
    batch_timeout_ms: int = Field(default=20, alias="BATCH_TIMEOUT_MS", ge=1, le=1000)
    worker_processes: int = Field(default=2, alias="WORKER_PROCESSES", ge=1, le=32)

    cache_ttl_seconds: int = Field(default=300, alias="CACHE_TTL_SECONDS", ge=1)
    cache_max_items: int = Field(default=2048, alias="CACHE_MAX_ITEMS", ge=1)


@lru_cache
def get_settings() -> Settings:
    return Settings()
