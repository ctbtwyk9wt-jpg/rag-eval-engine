"""Hybrid retriever: BM25 + cosine similarity fused with RRF."""

from __future__ import annotations

import numpy as np

from rag_eval_engine.embeddings.base import Embedder
from rag_eval_engine.models import Chunk, RetrievedChunk
from rag_eval_engine.retrieval.bm25 import BM25Okapi
from rag_eval_engine.retrieval.reader import Reader
from rag_eval_engine.retrieval.rrf import reciprocal_rank_fusion
from rag_eval_engine.store.base import DocumentStore

# The reader reorders this many of the best fused candidates.
READ_TOP = 20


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
        reader: Reader | None = None,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.rrf_k = rrf_k
        self.bm25_k1 = bm25_k1
        self.bm25_b = bm25_b
        self.reader = reader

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
        bm25_scores, vector_scores, fused = self._fuse(query, query_embedding, chunks, bm25)
        position = {chunk.id: index for index, chunk in enumerate(chunks)}

        ordered_ids = sorted(fused, key=lambda chunk_id: (-fused[chunk_id], chunk_id))
        if self.reader is not None:
            pool = [chunks[position[chunk_id]] for chunk_id in ordered_ids[: max(k, READ_TOP)]]
            texts = [f"{chunk.metadata.get('title', '')}: {chunk.text}" for chunk in pool]
            order = np.argsort(-self.reader.score(query, texts), kind="stable")
            ordered_ids = [pool[index].id for index in order]
        ordered_ids = ordered_ids[:k]
        results: list[RetrievedChunk] = []
        for rank, chunk_id in enumerate(ordered_ids, start=1):
            index = position[chunk_id]
            chunk = chunks[index]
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
                    bm25_score=round(float(bm25_scores[index]), 6),
                    vector_score=round(float(vector_scores[index]), 6),
                    rrf_score=round(float(fused[chunk_id]), 6),
                    rank=rank,
                    coverage=round(bm25.coverage(query, index), 6),
                )
            )
        return results

    def score_chunks(
        self, query: str, chunks: list[Chunk]
    ) -> tuple[list[float], list[float], dict[str, float]]:
        """Every chunk's BM25, vector, and fused score, for tests and for the ablation."""
        bm25 = BM25Okapi([chunk.text for chunk in chunks], k1=self.bm25_k1, b=self.bm25_b)
        return self._fuse(query, self.embedder.embed(query), chunks, bm25)

    def _fuse(
        self, query: str, query_embedding: list[float], chunks: list[Chunk], bm25: BM25Okapi
    ) -> tuple[list[float], list[float], dict[str, float]]:
        bm25_scores = bm25.scores(query)
        vector_scores = [
            cosine_similarity(query_embedding, chunk.embedding or self.embedder.embed(chunk.text))
            for chunk in chunks
        ]
        rankings = [
            [
                chunks[index].id
                for index in sorted(range(len(chunks)), key=lambda i: (-scores[i], chunks[i].id))
            ]
            for scores in (bm25_scores, vector_scores)
        ]
        weights = [1.0, getattr(self.embedder, "rank_weight", 1.0)]
        fused = reciprocal_rank_fusion(rankings, k=self.rrf_k, weights=weights)
        return bm25_scores, vector_scores, fused
