from functools import lru_cache

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "RAG API"
    environment: str = Field(default="development")

    anthropic_api_key: SecretStr
    llm_model: str = "claude-sonnet-4-6"
    llm_max_tokens: int = 1024
    llm_temperature: float = 0.0

    llama_parse_api_key: SecretStr
    llama_parse_tier: str = "agentic"
    llama_parse_version: str = "latest"

    embedding_model_name: str = "intfloat/multilingual-e5-small"
    embedding_dimension: int = 384
    embedding_passage_prefix: str = "passage: "
    embedding_query_prefix: str = "query: "

    reranker_model_name: str = "BAAI/bge-reranker-base"

    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_collection: str = "documents"

    celery_broker_url: str = "redis://localhost:6379/0"
    celery_result_backend: str = "redis://localhost:6379/1"

    chunking_strategy: str = "semantic"
    chunk_size: int = 512
    chunk_overlap: int = 50
    semantic_breakpoint_percentile: int = 95

    retrieval_top_k: int = 20
    rerank_top_n: int = 4

    max_query_rewrites: int = 2

    upload_dir: str = "data/uploads"

    rate_limit_query: str = "10/minute"
    rate_limit_ingest: str = "20/minute"


@lru_cache
def get_settings() -> Settings:
    return Settings()
