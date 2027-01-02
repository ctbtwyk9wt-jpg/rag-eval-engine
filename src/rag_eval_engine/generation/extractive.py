"""Extractive generator: answers with sentences from the passages, or says it found nothing."""

from __future__ import annotations

import asyncio
import math
from collections.abc import AsyncIterator
from typing import NamedTuple

from rag_eval_engine.generation.answer_type import holds_value, wanted_value
from rag_eval_engine.models import RetrievedChunk
from rag_eval_engine.retrieval.reader import Reader
from rag_eval_engine.textutil import (
    question_terms,
    share,
    split_question,
    split_sentences,
    terms,
)

# How sentences are chosen. Settled on evals/dev_dataset.jsonl.
MAX_SENTENCES = 3
# With a reader model: how far below the best sentence another one may score.
KEEP_WITHIN = 3.0
# Without one: what the title and the heading add, what the right kind of value adds, and how much
# of the question another sentence must add to be quoted too.
CONTEXT_WEIGHT = 0.5
VALUE_BONUS = 0.5
MUST_ADD = 0.25
# What a document about a special case loses when the question does not name that case.
SPECIAL_CASE = 0.25

UNSURE = "I could not find a clear answer in the documents. The closest passages say: "


class Sentence(NamedTuple):
    passage: int
    title: str
    context: str
    text: str


class ExtractiveGenerator:
    """Answer with sentences from the passages, chosen by a reader model or by shared words.

    Below ``min_confidence`` it says that it is not sure and quotes the closest sentences as such.
    Without a model, confidence is the share of the question's words that the answer has, weighted
    by rarity. With one, it is the reader's score for the best sentence.
    """

    name = "extractive"

    def __init__(self, reader: Reader | None = None, *, min_confidence: float = -math.inf) -> None:
        self.reader = reader
        self.min_confidence = min_confidence

    async def generate(self, query: str, chunks: list[RetrievedChunk]) -> str:
        if not chunks:
            return (
                "I could not find supporting passages in the knowledge base for this question. "
                "Ingest documents and retry."
            )
        answer, confidence = self.draft(query, chunks)
        return answer if confidence >= self.min_confidence else UNSURE + answer

    def draft(self, query: str, chunks: list[RetrievedChunk]) -> tuple[str, float]:
        """The answer it would give, and how sure it is that the passages hold one."""
        sentences = _sentences(chunks)
        parts = split_question(query)
        limit = MAX_SENTENCES if len(parts) == 1 else MAX_SENTENCES - 1
        picked: list[int] = []
        confidence = math.inf
        for part in parts:
            if self.reader is None:
                chosen, sure = _match(part, sentences, chunks, limit)
            else:
                chosen, sure = _read(self.reader, part, sentences, limit)
            picked += chosen
            # A double question is answered only if both halves are.
            confidence = min(confidence, sure)
        quotes = [sentences[index] for index in sorted(set(picked))]
        answer = " ".join(f"{quote.text.rstrip('.')} [{quote.passage}]." for quote in quotes)
        return answer, confidence

    async def stream(self, query: str, chunks: list[RetrievedChunk]) -> AsyncIterator[str]:
        answer = await self.generate(query, chunks)
        tokens = answer.split(" ")
        for index, token in enumerate(tokens):
            suffix = " " if index < len(tokens) - 1 else ""
            yield token + suffix
            await asyncio.sleep(0.012)


def _read(
    reader: Reader, question: str, sentences: list[Sentence], limit: int
) -> tuple[list[int], float]:
    score = reader.score(question, [f"{item.context}: {item.text}" for item in sentences])
    order = sorted(range(len(sentences)), key=lambda index: -score[index])
    best = float(score[order[0]])
    return [index for index in order[:limit] if score[index] >= best - KEEP_WITHIN], best


def _match(
    question: str, sentences: list[Sentence], chunks: list[RetrievedChunk], limit: int
) -> tuple[list[int], float]:
    wanted = set(question_terms(question))
    rarity = chunks[0].rarity
    kind = wanted_value(question)
    unasked = _special_cases({item.title for item in sentences}, wanted)
    scores = []
    for item in sentences:
        own = set(terms(item.text))
        score = share(wanted, own, rarity)
        score += CONTEXT_WEIGHT * share(wanted, own | set(terms(item.context)), rarity)
        score += VALUE_BONUS * holds_value(f"{item.context}: {item.text}", kind)
        score -= SPECIAL_CASE * (item.title in unasked)
        # Between equals, the passage that ranks higher.
        scores.append(score - 0.01 * item.passage)
    order = sorted(range(len(sentences)), key=lambda index: -scores[index])
    chosen = order[:1]
    best = sentences[chosen[0]]
    have = set(terms(f"{best.context} {best.text}"))
    # Half of a question answered by one document and half by another may be no answer at all, so
    # only the best sentence's document counts towards confidence.
    sure = set(have)
    for index in order[1:]:
        more = have | set(terms(sentences[index].text))
        if len(chosen) < limit and share(wanted, more - have, rarity) >= MUST_ADD:
            chosen.append(index)
            have = more
            if sentences[index].title == best.title:
                sure = sure | set(terms(sentences[index].text))
    passage = set(terms(f"{best.context} {chunks[best.passage - 1].text}"))
    confidence = (share(wanted, sure, rarity) + share(wanted, passage, rarity)) / 2
    own = [sentences[index] for index in chosen if sentences[index].title == best.title]
    answered = any(holds_value(f"{quote.context}: {quote.text}", kind) for quote in own)
    return chosen, confidence if answered else 0.0


def _special_cases(titles: set[str], wanted: set[str]) -> set[str]:
    """Titles such as "Rate limiting for Edge" next to "Rate limiting", if Edge was not asked about.

    Both documents use the words of the question, and the general one is meant.
    """
    words = {title: set(terms(title)) for title in titles}
    found = set()
    for title, special in words.items():
        for general in words.values():
            added, lost = special - general, general - special
            extends = len(added) > len(lost) and len(general & special) > len(general) / 2
            if extends and not added & wanted:
                found.add(title)
    return found


def _sentences(chunks: list[RetrievedChunk]) -> list[Sentence]:
    found: dict[str, Sentence] = {}
    for passage, chunk in enumerate(chunks, start=1):
        # The title tells which fleet "the median time was 35 minutes" is about.
        for heading, text in _candidate_sentences(chunk.text):
            context = f"{chunk.title} - {heading}" if heading else chunk.title
            found.setdefault(text, Sentence(passage, chunk.title, context, text))
    return list(found.values())


def _candidate_sentences(text: str) -> list[tuple[str, str]]:
    """Every sentence that can stand alone, with the heading above it."""
    sentences: list[tuple[str, str]] = []
    heading = ""
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line.startswith("#"):
            heading = line.lstrip("# ")
            continue
        for piece in split_sentences(line):
            if piece[0].islower() or (piece[-1] not in ".!?" and len(piece.split()) <= 6):
                continue
            sentences.append((heading, piece))
    return sentences or [("", text.strip())]
