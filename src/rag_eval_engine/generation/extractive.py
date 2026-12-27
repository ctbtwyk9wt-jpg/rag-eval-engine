"""Deterministic extractive grounded generator for zero-key demo and CI."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

from rag_eval_engine.models import RetrievedChunk
from rag_eval_engine.textutil import split_sentences, tokenize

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


class ExtractiveGenerator:
    name = "extractive"

    async def generate(self, query: str, chunks: list[RetrievedChunk]) -> str:
        if not chunks:
            return (
                "I could not find supporting passages in the knowledge base for this question. "
                "Ingest documents and retry."
            )
        selected = self._select_sentences(query, chunks)
        if not selected:
            top = chunks[0]
            snippet = _candidate_sentences(top.text)[:2] or [top.text.strip()]
            selected = [(1, sentence) for sentence in snippet]
        parts = [f"{sentence.rstrip('.')} [{index}]." for index, sentence in selected]
        return " ".join(parts)

    async def stream(self, query: str, chunks: list[RetrievedChunk]) -> AsyncIterator[str]:
        answer = await self.generate(query, chunks)
        tokens = answer.split(" ")
        for index, token in enumerate(tokens):
            suffix = " " if index < len(tokens) - 1 else ""
            yield token + suffix
            await asyncio.sleep(0.012)

    def _select_sentences(self, query: str, chunks: list[RetrievedChunk]) -> list[tuple[int, str]]:
        query_terms = _expand_terms(set(tokenize(query)) - QUERY_STOPWORDS)
        scored: list[tuple[float, int, int, str, set[str]]] = []
        for citation_index, chunk in enumerate(chunks, start=1):
            sentences = _candidate_sentences(chunk.text)
            for sentence_index, sentence in enumerate(sentences):
                sentence_terms = _expand_terms(set(tokenize(sentence)))
                if not sentence_terms:
                    continue
                matched = _matched_terms(query_terms, sentence_terms)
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


def _expand_terms(tokens: set[str]) -> set[str]:
    expanded = set(tokens)
    for token in tokens:
        if len(token) > 3 and token.endswith("s"):
            expanded.add(token[:-1])
        if len(token) > 4 and token.endswith("es"):
            expanded.add(token[:-2])
        if len(token) > 4 and token.endswith("ed"):
            expanded.add(token[:-2])
        if len(token) > 5 and token.endswith("ing"):
            expanded.add(token[:-3])
    return expanded


def _matched_terms(query_terms: set[str], sentence_terms: set[str]) -> set[str]:
    matched: set[str] = set()
    for query_term in query_terms:
        for sentence_term in sentence_terms:
            if query_term == sentence_term or _prefix_match(query_term, sentence_term):
                matched.add(query_term)
                break
    return matched


def _prefix_match(left: str, right: str) -> bool:
    if len(left) < 4 or len(right) < 4:
        return False
    return left.startswith(right) or right.startswith(left)
