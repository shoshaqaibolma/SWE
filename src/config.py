"""Centralized configuration via pydantic-settings.

All values come from environment variables (loaded from `.env` if present).
Defaults are chosen so the service runs in a reasonable mode even if some vars are unset.
"""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ---- LLM / embeddings ----
    openai_api_key: str = Field(default="", description="OpenAI API key for extraction + embeddings.")
    extraction_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 1536

    # ---- Auth ----
    memory_auth_token: str = Field(default="", description="If set, /turns /recall etc require Bearer auth.")

    # ---- Database ----
    postgres_host: str = "db"
    postgres_port: int = 5432
    postgres_db: str = "memory"
    postgres_user: str = "memory"
    postgres_password: str = "memory"

    # ---- Service ----
    service_port: int = 8080
    log_level: str = "INFO"

    # ---- Retrieval tuning ----
    recall_candidate_k: int = 50
    recall_final_k: int = 10
    enable_reranker: bool = True

    # ---- Iteration / feature flags ----
    # These let the eval script disable layers to reproduce CHANGELOG metrics.
    enable_extraction: bool = True            # v2+
    enable_typed_graph: bool = True           # v3+
    enable_associative_edges: bool = True     # v4+
    enable_episodes: bool = True              # v5+
    enable_hybrid_retrieval: bool = True      # v6+
    enable_priority_assembly: bool = True     # v7+

    @property
    def postgres_dsn(self) -> str:
        return (
            f"postgresql://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def auth_required(self) -> bool:
        return bool(self.memory_auth_token)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached accessor — instantiate the settings exactly once per process."""
    return Settings()
