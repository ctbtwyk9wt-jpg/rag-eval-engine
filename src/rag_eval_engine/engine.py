"""Application engine wiring store, retrieval, generation, and evaluation."""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

from rag_eval_engine.embeddings.factory import build_embedder
from rag_eval_engine.generation.citations import (
    build_citations,
    claim_groundedness,
    is_refusal,
    token_groundedness,
    verify_citations,
)
from rag_eval_engine.generation.factory import build_generator
from rag_eval_engine.ingestion.pipeline import IngestionPipeline
from rag_eval_engine.models import QueryResult, RetrievedChunk
from rag_eval_engine.observability import MetricsRegistry
from rag_eval_engine.retrieval.hybrid import HybridRetriever
from rag_eval_engine.retrieval.reader import Reader
from rag_eval_engine.settings import Settings
from rag_eval_engine.store.factory import build_store

logger = logging.getLogger("rag_eval_engine.engine")


class Engine:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.store = build_store(settings)
        self.embedder = build_embedder(settings)
        local = settings.embedding_provider == "local"
        reader = Reader(settings.model_cache_dir) if local else None
        self.generator = build_generator(settings, reader)
        self.retriever = HybridRetriever(
            self.store,
            self.embedder,
            rrf_k=settings.rrf_k,
            bm25_k1=settings.bm25_k1,
            bm25_b=settings.bm25_b,
            reader=reader,
            rephrase=getattr(self.generator, "rephrase", None),
        )
        self.ingestion = IngestionPipeline(self.store, self.embedder, settings)
        self.metrics = MetricsRegistry()
        self._started = False

    async def start(self) -> None:
        await self.store.connect()
        if self.settings.auto_ingest_sample_docs:
            results = await self.ingestion.ingest_directory(self.settings.resolved_sample_docs_dir)
            ingested = sum(1 for result in results if not result.skipped)
            logger.info(
                "sample corpus ready",
                extra={"event": "ingest_sample", "backend": self.store.backend_name},
            )
            self.metrics.set_gauge("rag_documents", float(len(await self.store.list_documents())))
            self.metrics.inc("rag_sample_ingest_total", value=float(ingested))
        self._started = True

    async def stop(self) -> None:
        await self.store.close()
        self._started = False

    async def ready(self) -> bool:
        return self._started and await self.store.ready()

    async def retrieve(self, query: str, *, k: int) -> tuple[str, list[RetrievedChunk]]:
        """The question as understood, with typos fixed, and the passages for it."""
        question = await self.retriever.correct(query)
        return question, await self.retriever.retrieve(question, k=k)

    async def query(
        self,
        query: str,
        *,
        k: int | None = None,
        request_id: str | None = None,
    ) -> QueryResult:
        started = time.perf_counter()
        request_id = request_id or uuid.uuid4().hex
        top_k = k or self.settings.retrieval_k
        question, retrieved = await self.retrieve(query, k=top_k)
        answer = await self.generator.generate(question, retrieved)
        verification = verify_citations(answer, retrieved)
        refused = is_refusal(answer)
        latency_ms = (time.perf_counter() - started) * 1000
        self.metrics.inc("rag_queries_total")
        self.metrics.observe_latency("rag_query_latency", latency_ms)
        return QueryResult(
            query=query,
            answer=answer,
            citations=build_citations(retrieved),
            retrieved=retrieved,
            citation_verification=verification,
            refused=refused,
            groundedness=None if refused else _groundedness(answer, retrieved),
            latency_ms=round(latency_ms, 3),
            request_id=request_id,
            provider=self.generator.name,
            embedding_provider=self.embedder.name,
            backend=self.store.backend_name,
        )

    async def stream_query(
        self,
        query: str,
        *,
        k: int | None = None,
        request_id: str | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        started = time.perf_counter()
        request_id = request_id or uuid.uuid4().hex
        top_k = k or self.settings.retrieval_k
        question, retrieved = await self.retrieve(query, k=top_k)
        yield {
            "event": "retrieval",
            "data": {
                "request_id": request_id,
                "retrieved": [chunk.model_dump() for chunk in retrieved],
                "citations": [citation.model_dump() for citation in build_citations(retrieved)],
            },
        }
        pieces: list[str] = []
        async for token in self.generator.stream(question, retrieved):
            pieces.append(token)
            yield {"event": "token", "data": {"text": token}}
        answer = "".join(pieces).strip()
        verification = verify_citations(answer, retrieved)
        refused = is_refusal(answer)
        latency_ms = (time.perf_counter() - started) * 1000
        self.metrics.inc("rag_queries_total")
        self.metrics.inc("rag_stream_queries_total")
        self.metrics.observe_latency("rag_query_latency", latency_ms)
        result = QueryResult(
            query=query,
            answer=answer,
            citations=build_citations(retrieved),
            retrieved=retrieved,
            citation_verification=verification,
            refused=refused,
            groundedness=None if refused else _groundedness(answer, retrieved),
            latency_ms=round(latency_ms, 3),
            request_id=request_id,
            provider=self.generator.name,
            embedding_provider=self.embedder.name,
            backend=self.store.backend_name,
        )
        yield {"event": "verification", "data": verification.model_dump()}
        yield {"event": "done", "data": result.model_dump(mode="json")}


def _groundedness(answer: str, chunks: list[RetrievedChunk]) -> float:
    return min(token_groundedness(answer, chunks), claim_groundedness(answer, chunks))
