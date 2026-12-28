"""Embedding provider protocol."""

from __future__ import annotations

from typing import Protocol


class Embedder(Protocol):
    """``rank_weight`` is the say its ranking gets next to BM25; 1.0 unless the class sets it."""

    name: str
    dim: int

    def embed(self, text: str) -> list[float]: ...

    def embed_many(self, texts: list[str]) -> list[list[float]]: ...
