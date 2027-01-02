"""Inline citation parsing, coverage, and hallucination checks."""

from __future__ import annotations

import re

from rag_eval_engine.models import Citation, CitationVerification, RetrievedChunk
from rag_eval_engine.textutil import content_tokens, split_sentences

CITATION_RE = re.compile(r"\[(\d+)\]")
REFUSAL_RE = re.compile(
    r"could not find|cannot (?:find|answer|determine)|can't (?:find|answer|determine)"
    r"|no (?:relevant )?information|not enough information|insufficient (?:context|information)"
    r"|context is insufficient"
    r"|(?:does|do) not (?:contain|mention|include|specify|provide|state|say)"
    r"|(?:is|are|was|were) not (?:\w+ly )?"
    r"(?:specified|mentioned|stated|provided|given|described|found)(?= (?:in|by|anywhere)\b|\W*$)",
    re.IGNORECASE,
)


def extract_citation_indices(answer: str) -> list[int]:
    seen: list[int] = []
    for match in CITATION_RE.finditer(answer):
        index = int(match.group(1))
        if index not in seen:
            seen.append(index)
    return seen


def is_refusal(answer: str) -> bool:
    """Whether the answer declines to answer. It matches wording: a heuristic for real LLMs."""
    first = next(iter(split_sentences(CITATION_RE.sub("", answer))), "")
    return not first or REFUSAL_RE.search(first) is not None


def build_citations(chunks: list[RetrievedChunk]) -> list[Citation]:
    citations: list[Citation] = []
    for index, chunk in enumerate(chunks, start=1):
        snippet = chunk.text.strip().replace("\n", " ")
        if len(snippet) > 220:
            snippet = snippet[:217].rstrip() + "..."
        citations.append(
            Citation(
                index=index,
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                source=chunk.source,
                title=chunk.title,
                snippet=snippet,
            )
        )
    return citations


def verify_citations(answer: str, chunks: list[RetrievedChunk]) -> CitationVerification:
    cited = extract_citation_indices(answer)
    valid_range = set(range(1, len(chunks) + 1))
    valid = [index for index in cited if index in valid_range]
    hallucinated = [index for index in cited if index not in valid_range]
    uncited = [index for index in sorted(valid_range) if index not in set(valid)]
    sentences = split_sentences(CITATION_RE.sub("", answer))
    cited_sentences = 0
    raw_sentences = split_sentences(answer)
    for sentence in raw_sentences:
        if CITATION_RE.search(sentence):
            cited_sentences += 1
    coverage = (cited_sentences / len(raw_sentences)) if raw_sentences else 0.0
    if not sentences and not raw_sentences:
        coverage = 0.0
    return CitationVerification(
        cited_indices=cited,
        valid_indices=valid,
        hallucinated_indices=hallucinated,
        uncited_chunk_indices=uncited,
        coverage=round(coverage, 4),
        ok=not hallucinated and bool(valid),
    )


def token_groundedness(answer: str, chunks: list[RetrievedChunk]) -> float:
    """Fraction of answer content tokens that appear in the retrieved context."""
    answer_tokens = content_tokens(CITATION_RE.sub(" ", answer))
    if not answer_tokens:
        return 0.0
    context = set()
    for chunk in chunks:
        context.update(content_tokens(chunk.text))
    grounded = sum(1 for token in answer_tokens if token in context)
    return round(grounded / len(answer_tokens), 4)


def claim_groundedness(
    answer: str, chunks: list[RetrievedChunk], *, threshold: float = 0.4
) -> float:
    """Share of answer sentences whose content tokens overlap retrieved context."""
    sentences = split_sentences(CITATION_RE.sub(" ", answer))
    if not sentences:
        return 0.0
    context = set()
    for chunk in chunks:
        context.update(content_tokens(chunk.text))
    grounded = 0
    considered = 0
    for sentence in sentences:
        tokens = content_tokens(sentence)
        if not tokens:
            continue
        considered += 1
        overlap = sum(1 for token in tokens if token in context) / len(tokens)
        if overlap >= threshold:
            grounded += 1
    if considered == 0:
        return 0.0
    return round(grounded / considered, 4)
