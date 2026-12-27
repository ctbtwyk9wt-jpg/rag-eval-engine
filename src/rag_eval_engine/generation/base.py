"""Generator protocol."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Protocol

from rag_eval_engine.models import RetrievedChunk


class Generator(Protocol):
    name: str

    async def generate(self, query: str, chunks: list[RetrievedChunk]) -> str: ...

    def stream(self, query: str, chunks: list[RetrievedChunk]) -> AsyncIterator[str]: ...
