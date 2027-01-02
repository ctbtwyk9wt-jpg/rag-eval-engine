"""Hybrid retriever: BM25 + cosine similarity fused with RRF."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Awaitable, Callable, Iterable
from itertools import zip_longest

import numpy as np

from rag_eval_engine.embeddings.base import Embedder
from rag_eval_engine.models import Chunk, RetrievedChunk
from rag_eval_engine.retrieval.bm25 import BM25Okapi
from rag_eval_engine.retrieval.reader import Reader
from rag_eval_engine.retrieval.rrf import reciprocal_rank_fusion
from rag_eval_engine.store.base import DocumentStore
from rag_eval_engine.textutil import (
    fix_typos,
    last_clause,
    question_terms,
    share,
    split_question,
    terms,
    tokenize,
)

# The reader reorders this many of the best fused candidates.
READ_TOP = 20
# The LLM that rephrases a question sees the titles of this many documents, the closest ones.
MAX_TITLES = 40
PAST_RE = re.compile(
    r"\b(?:was|were|did|had|used to|old|older|former|formerly|previously|legacy|retired|replaced"
    r"|superseded|deprecated|before \w+ \d{4})\b",
    re.IGNORECASE,
)
PRESENT_RE = re.compile(r"\b(?:now|today|nowadays|current|currently|still)\b", re.IGNORECASE)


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
        rephrase: Callable[[str, list[str]], Awaitable[list[str]]] | None = None,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.rrf_k = rrf_k
        self.bm25_k1 = bm25_k1
        self.bm25_b = bm25_b
        self.reader = reader
        self.rephrase = rephrase

    async def correct(self, query: str) -> str:
        """The question with the typos fixed that the documents allow to recognise."""
        chunks = await self._candidates({query: self.embedder.embed(query)}, 40)
        return fix_typos(query, Counter(w for chunk in chunks for w in tokenize(chunk.passage)))

    async def retrieve(self, query: str, *, k: int = 6) -> list[RetrievedChunk]:
        parts = split_question(query)
        vectors = self._embed(parts)
        chunks = await self._candidates(vectors, max(k * 8, 24))
        if not chunks:
            return []

        documents = {document.id: document for document in await self.store.list_documents()}
        bm25 = self._index(chunks)
        scores = [self._fuse([part], vectors, chunks, bm25) for part in parts]
        ranked = [
            self._rank(part, fused, chunks, bm25, k)
            for part, (_, _, fused) in zip(parts, scores, strict=True)
        ]
        orders = [order for order, _ in ranked]

        other_words = [
            [] if sure else await self._rephrase(part, fused, chunks)
            for part, (_, sure), (_, _, fused) in zip(parts, ranked, scores, strict=True)
        ]
        if extra := [query for queries in other_words for query in queries]:
            known = {chunk.id for chunk in chunks}
            wanted = self._embed(extra)
            found = await self._candidates(wanted, max(k * 8, 24))
            vectors |= wanted
            chunks = [*chunks, *(chunk for chunk in found if chunk.id not in known)]
            bm25 = self._index(chunks)
            scores = [
                self._fuse([part, *queries], vectors, chunks, bm25)
                for part, queries in zip(parts, other_words, strict=True)
            ]
            # Taking turns, a bad guess cannot push out the best passages for the question itself.
            orders = [
                _take_turns([self._order(part, fused, chunks, bm25), order])[:k]
                if queries
                else order
                for part, queries, order, (_, _, fused) in zip(
                    parts, other_words, orders, scores, strict=True
                )
            ]
        # Each half of a double question gets its turn, so neither pushes the other out.
        best = _take_turns(orders)[:k]
        rarity = bm25.rarity(query)
        results: list[RetrievedChunk] = []
        for rank, index in enumerate(best, start=1):
            chunk = chunks[index]
            document = documents.get(chunk.document_id)
            words, vector, fused = (max(s[i][index] for s in scores) for i in range(3))
            results.append(
                RetrievedChunk(
                    chunk_id=chunk.id,
                    document_id=chunk.document_id,
                    source=chunk.source,
                    title=document.title if document else chunk.metadata.get("title", chunk.source),
                    ordinal=chunk.ordinal,
                    text=chunk.text,
                    metadata=chunk.metadata,
                    bm25_score=round(float(words), 6),
                    vector_score=round(float(vector), 6),
                    rrf_score=round(float(fused), 6),
                    rank=rank,
                    coverage=round(share(set(rarity), set(bm25.doc_freqs[index]), rarity), 6),
                    rarity=rarity,
                )
            )
        return results

    def _embed(self, questions: list[str]) -> dict[str, list[float]]:
        return dict(zip(questions, self.embedder.embed_many(questions), strict=True))

    async def _candidates(self, vectors: dict[str, list[float]], limit: int) -> list[Chunk]:
        candidate_fn = getattr(self.store, "candidate_chunks", None)
        if not callable(candidate_fn):
            return await self.store.list_chunks()
        found: dict[str, Chunk] = {}
        for part, vector in vectors.items():
            found |= {chunk.id: chunk for chunk in await candidate_fn(part, vector, limit=limit)}
        return list(found.values())

    async def _rephrase(self, part: str, fused: list[float], chunks: list[Chunk]) -> list[str]:
        if self.rephrase is None:
            return []
        closest = sorted(range(len(chunks)), key=lambda i: (-fused[i], chunks[i].id))
        titles = dict.fromkeys(
            str(chunks[i].metadata.get("title", chunks[i].source)) for i in closest
        )
        # Sorted, the list stays the same from one question to the next, and the LLM can reuse it.
        return await self.rephrase(part, sorted(list(titles)[:MAX_TITLES]))

    def _rank(
        self, part: str, fused: list[float], chunks: list[Chunk], bm25: BM25Okapi, k: int
    ) -> tuple[list[int], bool]:
        """The best chunks, and whether the reader is sure that one of them has the answer."""
        order = self._order(part, fused, chunks, bm25)
        if self.reader is None or not order:
            return order[:k], False
        order = order[: max(k, READ_TOP)]
        read = self.reader.score(part, [chunks[i].passage for i in order])
        return [order[i] for i in np.argsort(-read, kind="stable")][:k], bool(read.max() > 0)

    def _order(
        self, part: str, fused: list[float], chunks: list[Chunk], bm25: BM25Okapi
    ) -> list[int]:
        current = {
            term
            for chunk, words in zip(chunks, bm25.doc_freqs, strict=True)
            if not chunk.metadata.get("outdated")
            for term in words
        }
        allowed = [i for i, chunk in enumerate(chunks) if _applies(part, chunk, current)]
        return sorted(allowed, key=lambda i: (-fused[i], chunks[i].id))

    def score_chunks(
        self, query: str, chunks: list[Chunk]
    ) -> tuple[list[float], list[float], list[float]]:
        """Every chunk's BM25, vector, and fused score, for the ablation."""
        return self._fuse([query], self._embed([query]), chunks, self._index(chunks))

    def _index(self, chunks: list[Chunk]) -> BM25Okapi:
        return BM25Okapi([chunk.passage for chunk in chunks], k1=self.bm25_k1, b=self.bm25_b)

    def _fuse(
        self,
        questions: list[str],
        vectors: dict[str, list[float]],
        chunks: list[Chunk],
        bm25: BM25Okapi,
    ) -> tuple[list[float], list[float], list[float]]:
        """Every wording of the question is searched for twice, and every search counts the same."""
        rankings: list[list[str]] = []
        weights: list[float] = []
        words, meaning = [], []
        for question in questions:
            words.append(bm25.scores(question))
            meaning.append(
                [
                    cosine_similarity(
                        vectors[question], chunk.embedding or self.embedder.embed(chunk.passage)
                    )
                    for chunk in chunks
                ]
            )
            # A chunk without a shared word has no place in the ranking by words.
            shared = [i for i, score in enumerate(words[-1]) if score > 0]
            for scores, ranked in ((words[-1], shared), (meaning[-1], range(len(chunks)))):
                order = sorted(ranked, key=lambda i, by=scores: (-by[i], chunks[i].id))
                rankings.append([chunks[i].id for i in order])
            weights += [1.0, getattr(self.embedder, "rank_weight", 1.0)]
        fused = reciprocal_rank_fusion(rankings, k=self.rrf_k, weights=weights)
        return (
            [max(column) for column in zip(*words, strict=True)],
            [max(column) for column in zip(*meaning, strict=True)],
            [fused[chunk.id] for chunk in chunks],
        )


def _take_turns(orders: Iterable[list[int]]) -> list[int]:
    turns = (index for turn in zip_longest(*orders) for index in turn)
    return list(dict.fromkeys(index for index in turns if index is not None))


def _applies(question: str, chunk: Chunk, current: set[str]) -> bool:
    """A document marked as superseded answers only questions about the past or about itself."""
    if not chunk.metadata.get("outdated"):
        return True
    # "What is it now, and what was it before?": "now" is not about the second half.
    question = last_clause(question)
    if PRESENT_RE.search(question):
        return False
    title = set(terms(str(chunk.metadata.get("title", ""))))
    named = set(question_terms(question)) & title - current
    return bool(named) or PAST_RE.search(question) is not None
