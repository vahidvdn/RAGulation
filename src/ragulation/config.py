"""Runtime configuration, loaded from environment variables and `.env`."""

from functools import lru_cache

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All settings are overridable with a `RAGULATION_` prefixed env var."""

    model_config = SettingsConfigDict(
        env_prefix="RAGULATION_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLMs, as "<provider>:<model>" strings understood by LangChain's init_chat_model.
    chat_model: str = "anthropic:claude-opus-5-5"
    # Cheaper model for bulk work: graph extraction, LLM-as-judge.
    worker_model: str = "anthropic:claude-haiku-5-5"
    # Embeddings, as "<provider>:<model>" for LangChain's init_embeddings.
    # The default runs locally, so no extra API key is needed.
    embedding_model: str = "huggingface:sentence-transformers/all-MiniLM-L6-v2"

    # Vector store
    qdrant_url: str = "http://localhost:6333"

    # Graph store
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: SecretStr = SecretStr("ragulation")

    # Paths
    data_dir: str = "data"
    evals_dir: str = "evals"

    # Agentic RAG stop rules (used from Phase 5)
    agent_max_steps: int = Field(default=6, ge=1)


@lru_cache
def get_settings() -> Settings:
    return Settings()
