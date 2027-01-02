"""Domain models shared by ingestion, retrieval, generation, and evaluation."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field


def utcnow() -> datetime:
    return datetime.now(UTC)


class Document(BaseModel):
    id: str
    source: str
    title: str
    content: str
    content_hash: str
    media_type: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    chunk_count: int = 0
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)


class Chunk(BaseModel):
    id: str
    document_id: str
    source: str
    ordinal: int
    text: str
    token_count: int
    metadata: dict[str, Any] = Field(default_factory=dict)
    embedding: list[float] | None = None

    @property
    def passage(self) -> str:
        """The text with its title: "it is 35 minutes" alone does not say for which system."""
        return f"{self.metadata.get('title', self.source)}\n{self.text}"


class RetrievedChunk(BaseModel):
    chunk_id: str
    document_id: str
    source: str
    title: str
    ordinal: int
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    bm25_score: float
    vector_score: float
    rrf_score: float
    rank: int
    coverage: float = 1.0
    # How rare each word of the question is in the documents, for choosing sentences.
    rarity: dict[str, float] = Field(default_factory=dict, exclude=True)


class Citation(BaseModel):
    index: int
    chunk_id: str
    document_id: str
    source: str
    title: str
    snippet: str


class CitationVerification(BaseModel):
    cited_indices: list[int]
    valid_indices: list[int]
    hallucinated_indices: list[int]
    uncited_chunk_indices: list[int]
    coverage: float
    ok: bool


class QueryResult(BaseModel):
    query: str
    answer: str
    citations: list[Citation]
    retrieved: list[RetrievedChunk]
    citation_verification: CitationVerification
    refused: bool
    groundedness: float | None
    latency_ms: float
    request_id: str
    provider: str
    embedding_provider: str
    backend: str


class IngestResult(BaseModel):
    document: Document
    created: bool
    replaced: bool
    skipped: bool
