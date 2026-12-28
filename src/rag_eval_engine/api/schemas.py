"""HTTP request and response schemas."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class DocumentIngestRequest(BaseModel):
    source: str = Field(min_length=1)
    content: str = Field(min_length=1)
    media_type: str = "text/plain"
    title: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class QueryRequest(BaseModel):
    query: str = Field(min_length=1)
    k: int | None = Field(default=None, ge=1, le=50)


class EvalRunRequest(BaseModel):
    k: int | None = Field(default=None, ge=1, le=50)
    min_recall: float | None = None
    min_mrr: float | None = None
    min_ndcg: float | None = None
    min_groundedness: float | None = None
    min_answer_accuracy: float | None = None
    min_refusal_rate: float | None = None
