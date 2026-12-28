"""Extractive generator: answers with sentences from the passages, or says it found nothing."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

import numpy as np

from rag_eval_engine.embeddings.base import Embedder
from rag_eval_engine.models import RetrievedChunk
from rag_eval_engine.textutil import expand_terms, matched_terms, split_sentences, tokenize

QUERY_STOPWORDS = {
    "what",
    "which",
    "how",
    "does",
    "do",
    "the",
    "a",
    "an",
    "in",
    "of",
    "for",
    "to",
    "and",
    "is",
    "are",
    "must",
}


# How sentences are chosen when an embedding model is available. Settled on evals/dev_dataset.jsonl.
WORD_OVERLAP_WEIGHT = 0.25
MAX_SENTENCES = 2
KEEP_WITHIN = 0.1

REFUSAL = "I could not find an answer to this in the documents. The closest passage is [1]."


class ExtractiveGenerator:
    """Pick sentences by meaning if ``embedder`` is given, otherwise by shared words.

    Below ``min_confidence`` it refuses. Confidence is the share of the question's words that the
    best passage contains, weighted by rarity, plus the similarity of the best sentence if there
    is a model to measure it. Rare words catch "Mount Everest"; similarity rescues paraphrases.
    """

    name = "extractive"

    def __init__(self, embedder: Embedder | None = None, *, min_confidence: float = 0.0) -> None:
        self.embedder = embedder
        self.min_confidence = min_confidence

    async def generate(self, query: str, chunks: list[RetrievedChunk]) -> str:
        if not chunks:
            return (
                "I could not find supporting passages in the knowledge base for this question. "
                "Ingest documents and retry."
            )
        answer, confidence = self.draft(query, chunks)
        return answer if confidence >= self.min_confidence else REFUSAL

    def draft(self, query: str, chunks: list[RetrievedChunk]) -> tuple[str, float]:
        """The answer it would give, and how sure it is that the passages hold one."""
        if self.embedder is None:
            selected, similarity = self._select_sentences(query, chunks), 0.0
        else:
            selected, similarity = self._select_by_meaning(self.embedder, query, chunks)
        if not selected:
            top = chunks[0]
            snippet = _candidate_sentences(top.text)[:2] or [top.text.strip()]
            selected = [(1, sentence) for sentence in snippet]
        answer = " ".join(f"{sentence.rstrip('.')} [{index}]." for index, sentence in selected)
        return answer, similarity + max(chunk.coverage for chunk in chunks)

    async def stream(self, query: str, chunks: list[RetrievedChunk]) -> AsyncIterator[str]:
        answer = await self.generate(query, chunks)
        tokens = answer.split(" ")
        for index, token in enumerate(tokens):
            suffix = " " if index < len(tokens) - 1 else ""
            yield token + suffix
            await asyncio.sleep(0.012)

    def _select_by_meaning(
        self, embedder: Embedder, query: str, chunks: list[RetrievedChunk]
    ) -> tuple[list[tuple[int, str]], float]:
        found: dict[str, tuple[int, str]] = {}
        for index, chunk in enumerate(chunks, start=1):
            for sentence in _candidate_sentences(chunk.text):
                # The title tells which fleet "the median time was 35 minutes" is about.
                found.setdefault(sentence, (index, f"{chunk.title}: {sentence}"))
        sentences = list(found)
        vectors = np.array(embedder.embed_many([query, *(text for _, text in found.values())]))
        similarity = vectors[1:] @ vectors[0]
        terms = expand_terms(set(tokenize(query)) - QUERY_STOPWORDS)
        overlap = [
            len(matched_terms(terms, expand_terms(set(tokenize(sentence))))) / max(len(terms), 1)
            for sentence in sentences
        ]
        score = similarity + WORD_OVERLAP_WEIGHT * np.array(overlap)
        best = np.argsort(-score, kind="stable")[:MAX_SENTENCES]
        picked = sorted(int(i) for i in best if score[i] >= score[best[0]] - KEEP_WITHIN)
        return [(found[sentences[i]][0], sentences[i]) for i in picked], float(similarity.max())

    def _select_sentences(self, query: str, chunks: list[RetrievedChunk]) -> list[tuple[int, str]]:
        query_terms = expand_terms(set(tokenize(query)) - QUERY_STOPWORDS)
        scored: list[tuple[float, int, int, str, set[str]]] = []
        for citation_index, chunk in enumerate(chunks, start=1):
            sentences = _candidate_sentences(chunk.text)
            for sentence_index, sentence in enumerate(sentences):
                sentence_terms = expand_terms(set(tokenize(sentence)))
                if not sentence_terms:
                    continue
                matched = matched_terms(query_terms, sentence_terms)
                overlap = len(matched)
                density = overlap / max(len(query_terms), 1)
                length_penalty = 0.0 if 40 <= len(sentence) <= 280 else -0.08
                score = (2.0 * overlap) + density + (0.25 / citation_index) + length_penalty
                scored.append((score, citation_index, sentence_index, sentence.strip(), matched))
        scored.sort(key=lambda item: (-item[0], item[1], item[2]))
        has_overlap = any(item[4] for item in scored)
        picked: list[tuple[int, int, str]] = []
        per_chunk: dict[int, int] = {}
        seen_sentences: set[str] = set()
        covered: set[str] = set()
        for score, citation_index, sentence_index, sentence, matched in scored:
            normalized = sentence.lower()
            if normalized in seen_sentences:
                continue
            if has_overlap and not matched:
                continue
            if citation_index > 2 and len(matched) < 2:
                continue
            if picked and not (matched - covered):
                continue
            if per_chunk.get(citation_index, 0) >= 2:
                continue
            if score <= 0 and picked:
                continue
            picked.append((citation_index, sentence_index, sentence))
            per_chunk[citation_index] = per_chunk.get(citation_index, 0) + 1
            seen_sentences.add(normalized)
            covered.update(matched)
            if len(picked) >= 3 or (query_terms and covered >= query_terms):
                break
        picked.sort(key=lambda item: (item[0], item[1]))
        return [(citation_index, sentence) for citation_index, _sentence_index, sentence in picked]


def _candidate_sentences(text: str) -> list[str]:
    sentences: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        pieces = split_sentences(line) or [line]
        for piece in pieces:
            cleaned = piece.strip()
            if not cleaned:
                continue
            if cleaned[0].islower():
                continue
            if cleaned[-1] not in ".!?" and len(cleaned.split()) <= 6:
                continue
            sentences.append(cleaned)
    if not sentences:
        cleaned = text.strip()
        if cleaned:
            sentences.append(cleaned)
    return sentences
