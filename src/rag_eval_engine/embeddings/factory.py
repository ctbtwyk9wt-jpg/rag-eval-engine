"""Construct the configured embedding provider."""

from __future__ import annotations

from rag_eval_engine.embeddings.base import Embedder
from rag_eval_engine.embeddings.hashing import HashingEmbedder
from rag_eval_engine.embeddings.local import LocalEmbedder
from rag_eval_engine.embeddings.remote import OllamaEmbedder, OpenAIEmbedder
from rag_eval_engine.settings import Settings


def build_embedder(settings: Settings) -> Embedder:
    if settings.embedding_provider == "openai":
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required when EMBEDDING_PROVIDER=openai")
        return OpenAIEmbedder(
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
            model=settings.openai_embedding_model,
            dim=settings.embedding_dim,
            timeout=settings.llm_timeout_seconds,
        )
    if settings.embedding_provider == "ollama":
        return OllamaEmbedder(
            base_url=settings.ollama_base_url,
            model=settings.ollama_embedding_model,
            dim=settings.embedding_dim,
            timeout=settings.llm_timeout_seconds,
        )
    if settings.embedding_provider == "local":
        if settings.embedding_dim != LocalEmbedder.dim:
            raise ValueError(f"EMBEDDING_PROVIDER=local needs EMBEDDING_DIM={LocalEmbedder.dim}")
        return LocalEmbedder(settings.model_cache_dir)
    return HashingEmbedder(dim=settings.embedding_dim)
