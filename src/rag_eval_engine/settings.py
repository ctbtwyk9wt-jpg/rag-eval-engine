"""Typed application settings loaded from environment variables and `.env`."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "rag-eval-engine"
    environment: str = "development"
    log_level: str = "INFO"
    host: str = "0.0.0.0"
    port: int = 8000

    backend: Literal["memory", "postgres"] = "memory"
    database_url: str = "postgresql://rag:rag@localhost:5432/rag"

    embedding_provider: Literal["hash", "local", "openai", "ollama"] = "hash"
    embedding_dim: int = 384
    model_cache_dir: Path = Path.home() / ".cache" / "rag-eval-engine"
    openai_api_key: str | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    openai_embedding_model: str = "text-embedding-3-small"
    ollama_base_url: str = "http://localhost:11434"
    ollama_embedding_model: str = "nomic-embed-text"

    llm_provider: Literal["extractive", "openai", "ollama"] = "extractive"
    openai_chat_model: str = "gpt-4o-mini"
    # The model the README's numbers were measured with.
    ollama_chat_model: str = "huggingface.co/ggml-org/Qwen3.5-4B-GGUF:Q4_K_M"
    # Without a GPU the first reply, which loads the model, can take over a minute.
    llm_timeout_seconds: float = 180.0
    # Below this the extractive generator refuses to answer. Unset means the value tuned for the
    # embedding provider, see generation/factory.py.
    answer_min_confidence: float | None = None

    chunk_size: int = Field(default=700, ge=64)
    chunk_overlap: int = Field(default=120, ge=0)
    retrieval_k: int = Field(default=6, ge=1, le=50)
    rrf_k: int = Field(default=60, ge=1)
    bm25_k1: float = Field(default=1.5, gt=0)
    bm25_b: float = Field(default=0.75, ge=0, le=1)

    sample_docs_dir: Path = Path("data/sample_docs")
    golden_dataset_path: Path = Path("evals/golden_dataset.jsonl")
    auto_ingest_sample_docs: bool = True

    # The default configuration is deterministic, so these sit less than one question (1/80) below
    # its scores: losing a single question is already a regression.
    eval_min_recall: float = 0.77
    eval_min_mrr: float = 0.685
    eval_min_ndcg: float = 0.70
    eval_min_answer_accuracy: float = 0.405
    eval_min_refusal_rate: float = 0.88
    eval_min_groundedness: float = 0.95
    eval_k: int = Field(default=5, ge=1, le=50)

    @field_validator("chunk_overlap")
    @classmethod
    def overlap_lt_chunk_size(cls, value: int, info) -> int:  # type: ignore[no-untyped-def]
        chunk_size = info.data.get("chunk_size", 700)
        if value >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return value

    @field_validator("openai_api_key", mode="before")
    @classmethod
    def empty_key_to_none(cls, value: object) -> object:
        if value == "":
            return None
        return value

    def resolve_path(self, path: Path) -> Path:
        if path.is_absolute():
            return path
        cwd_candidate = Path.cwd() / path
        if cwd_candidate.exists():
            return cwd_candidate
        repo_candidate = _repo_root() / path
        if repo_candidate.exists():
            return repo_candidate
        return cwd_candidate

    @property
    def resolved_sample_docs_dir(self) -> Path:
        return self.resolve_path(self.sample_docs_dir)

    @property
    def resolved_golden_dataset_path(self) -> Path:
        return self.resolve_path(self.golden_dataset_path)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def reset_settings_cache() -> None:
    get_settings.cache_clear()
