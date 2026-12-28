"""Shared tokenization and hashing helpers."""

from __future__ import annotations

import hashlib
import re

TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?", re.IGNORECASE)
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])")
COMPOUND_RE = re.compile(r",?\s+and\s+(?=(?:how|what|which|when|where|who|why)\b)", re.IGNORECASE)
STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "and",
        "or",
        "but",
        "if",
        "then",
        "else",
        "when",
        "at",
        "by",
        "for",
        "with",
        "about",
        "against",
        "between",
        "into",
        "through",
        "during",
        "before",
        "after",
        "above",
        "below",
        "to",
        "from",
        "up",
        "down",
        "in",
        "out",
        "on",
        "off",
        "over",
        "under",
        "again",
        "further",
        "once",
        "here",
        "there",
        "all",
        "any",
        "both",
        "each",
        "few",
        "more",
        "most",
        "other",
        "some",
        "such",
        "no",
        "nor",
        "not",
        "only",
        "own",
        "same",
        "so",
        "than",
        "too",
        "very",
        "can",
        "will",
        "just",
        "should",
        "now",
        "of",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "have",
        "has",
        "had",
        "do",
        "does",
        "did",
        "this",
        "that",
        "these",
        "those",
        "it",
        "its",
        "as",
        "how",
        "what",
        "which",
        "who",
        "whom",
        "why",
        "where",
        "must",
        "may",
        "might",
        "shall",
        "could",
        "would",
    }
)


def tokenize(text: str) -> list[str]:
    return [match.group(0).lower() for match in TOKEN_RE.finditer(text)]


def content_tokens(text: str) -> list[str]:
    return [token for token in tokenize(text) if token not in STOPWORDS and len(token) > 1]


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def stable_id(prefix: str, *parts: str) -> str:
    digest = hashlib.sha256("::".join(parts).encode("utf-8")).hexdigest()[:16]
    return f"{prefix}_{digest}"


def split_sentences(text: str) -> list[str]:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    parts = SENTENCE_RE.split(cleaned)
    return [part.strip() for part in parts if part.strip()]


def expand_terms(tokens: set[str]) -> set[str]:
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


def matched_terms(query_terms: set[str], sentence_terms: set[str]) -> set[str]:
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


def split_question(question: str) -> list[str]:
    """ "How long is X, and when does Y?" is two questions, and each needs its own passage."""
    return COMPOUND_RE.split(question)
