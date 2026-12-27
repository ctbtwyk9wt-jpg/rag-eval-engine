"""Pluggable embedding providers."""

from rag_eval_engine.embeddings.factory import build_embedder

__all__ = ["build_embedder"]
