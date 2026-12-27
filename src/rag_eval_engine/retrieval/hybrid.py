"""Hybrid retriever: BM25 + cosine similarity fused with RRF."""

from __future__ import annotations

import numpy as np

from rag_eval_engine.embeddings.base import Embedder
from rag_eval_engine.models import Chunk, RetrievedChunk
from rag_eval_engine.retrieval.bm25 import BM25Okapi
from rag_eval_engine.retrieval.rrf import reciprocal_rank_fusion
from rag_eval_engine.store.base import DocumentStore


def cosine_similarity(left: list[float], right: list[float]) -> float:
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


class HybridRetriever:
    def __init__(
        self,
        store: DocumentStore,
        embedder: Embedder,
        *,
        rrf_k: int = 60,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.rrf_k = rrf_k
        self.bm25_k1 = bm25_k1
        self.bm25_b = bm25_b

    async def retrieve(self, query: str, *, k: int = 6) -> list[RetrievedChunk]:
        query_embedding = self.embedder.embed(query)
        candidate_fn = getattr(self.store, "candidate_chunks", None)
        if callable(candidate_fn):
            chunks = await candidate_fn(query, query_embedding, limit=max(k * 8, 24))
        else:
            chunks = await self.store.list_chunks()
        if not chunks:
            return []

        documents = {document.id: document for document in await self.store.list_documents()}
        bm25 = BM25Okapi([chunk.text for chunk in chunks], k1=self.bm25_k1, b=self.bm25_b)
        bm25_scores = bm25.scores(query)

        vector_scores: list[float] = []
        for chunk in chunks:
            embedding = chunk.embedding or self.embedder.embed(chunk.text)
            vector_scores.append(cosine_similarity(query_embedding, embedding))

        bm25_ranking = [
            chunks[index].id
            for index in sorted(range(len(chunks)), key=lambda i: (-bm25_scores[i], chunks[i].id))
        ]
        vector_ranking = [
            chunks[index].id
            for index in sorted(range(len(chunks)), key=lambda i: (-vector_scores[i], chunks[i].id))
        ]
        fused = reciprocal_rank_fusion([bm25_ranking, vector_ranking], k=self.rrf_k)
        by_id = {chunk.id: chunk for chunk in chunks}
        bm25_by_id = {chunk.id: bm25_scores[i] for i, chunk in enumerate(chunks)}
        vector_by_id = {chunk.id: vector_scores[i] for i, chunk in enumerate(chunks)}

        ordered_ids = sorted(fused, key=lambda chunk_id: (-fused[chunk_id], chunk_id))[:k]
        results: list[RetrievedChunk] = []
        for rank, chunk_id in enumerate(ordered_ids, start=1):
            chunk = by_id[chunk_id]
            document = documents.get(chunk.document_id)
            results.append(
                RetrievedChunk(
                    chunk_id=chunk.id,
                    document_id=chunk.document_id,
                    source=chunk.source,
                    title=document.title if document else chunk.metadata.get("title", chunk.source),
                    ordinal=chunk.ordinal,
                    text=chunk.text,
                    metadata=chunk.metadata,
                    bm25_score=round(float(bm25_by_id[chunk_id]), 6),
                    vector_score=round(float(vector_by_id[chunk_id]), 6),
                    rrf_score=round(float(fused[chunk_id]), 6),
                    rank=rank,
                )
            )
        return results

    def score_chunks(
        self, query: str, chunks: list[Chunk]
    ) -> tuple[list[float], list[float], dict[str, float]]:
        """Expose raw scores for tests without going through the store."""
        bm25 = BM25Okapi([chunk.text for chunk in chunks], k1=self.bm25_k1, b=self.bm25_b)
        bm25_scores = bm25.scores(query)
        query_embedding = self.embedder.embed(query)
        vector_scores = [
            cosine_similarity(query_embedding, chunk.embedding or self.embedder.embed(chunk.text))
            for chunk in chunks
        ]
        bm25_ranking = [
            chunks[index].id
            for index in sorted(range(len(chunks)), key=lambda i: (-bm25_scores[i], chunks[i].id))
        ]
        vector_ranking = [
            chunks[index].id
            for index in sorted(range(len(chunks)), key=lambda i: (-vector_scores[i], chunks[i].id))
        ]
        fused = reciprocal_rank_fusion([bm25_ranking, vector_ranking], k=self.rrf_k)
        return bm25_scores, vector_scores, fused
