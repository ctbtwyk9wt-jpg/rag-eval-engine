"""Shared tokenization and hashing helpers."""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from functools import lru_cache
from os.path import commonprefix

import snowballstemmer

TOKEN_RE = re.compile(r"[^\W_]+(?:'[^\W\d_]+)?")
# A level such as "SEV-4", which people also write "sev4".
LEVEL_RE = re.compile(r"\b([^\W\d_]+)-(\d+)\b")
# The month, not the verb.
MAY_RE = re.compile(r"\b\d{1,2} May\b|\bMay \d{1,4}\b")
GAP_RE = re.compile(r"(?<=[.!?])\s+")
ASKS = r"(?:(?:for|from|in|at|on|by|to|with)\s+)?(?:how|what|which|when|where|who|why)\b"
COMPOUND_RE = re.compile(rf",?\s+and\s+(?={ASKS})|(?<=\?)\s+(?={ASKS})", re.IGNORECASE)
REFERS_BACK_RE = re.compile(r"\b(?:it|its|they|them|their|those|this|these)\b", re.IGNORECASE)
# These say what kind of answer is wanted, not what the question is about.
KIND_RE = re.compile(
    r"\bhow\s+(?:big|early|far|fast|frequently|large|late|long|many|much|often|quickly|regularly"
    r"|soon)\b|\bwhat\s+caused\b|\b(?:what|which)\s+(?:day|date|month)s?\b",
    re.IGNORECASE,
)
ENGLISH = snowballstemmer.stemmer("english")
RUSSIAN = snowballstemmer.stemmer("russian")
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
        "am",
        "i",
        "me",
        "my",
        "mine",
        "we",
        "us",
        "our",
        "ours",
        "you",
        "your",
        "yours",
        "he",
        "him",
        "his",
        "she",
        "her",
        "they",
        "them",
        "their",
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


@lru_cache(maxsize=65536)
def _stem(token: str) -> str:
    return (ENGLISH if token.isascii() else RUSSIAN).stemWord(token)


def terms(text: str) -> list[str]:
    """What a text is about: its content words, with the forms of one word made equal."""
    words = [
        _stem(token)
        for token in tokenize(text)
        if token not in STOPWORDS and (len(token) > 1 or token.isdigit())
    ]
    levels = [(name + level).lower() for name, level in LEVEL_RE.findall(text)]
    return words + levels + ["may"] * len(MAY_RE.findall(text))


def question_terms(question: str) -> list[str]:
    """Like ``terms``, without the "often" of "how often": it says what kind of answer is wanted."""
    return terms(KIND_RE.sub(" ", question))


def split_sentences(text: str) -> list[str]:
    parts: list[str] = []
    for piece in GAP_RE.split(" ".join(text.split())):
        # "e.g. the store" goes on in lower case: the dot did not end the sentence.
        if parts and piece[:1].islower():
            parts[-1] += f" {piece}"
        elif piece:
            parts.append(piece)
    return parts


def share(wanted: set[str], present: set[str], rarity: dict[str, float]) -> float:
    """How much of ``wanted`` is present, from 0 to 1, where a rare word counts for more."""
    weight = {term: rarity.get(term, 1.0) for term in sorted(wanted)}
    total = sum(weight.values())
    found = sum(weight[term] for term in weight if term in present or _has_form(term, present))
    return found / total if total else 0.0


def _has_form(term: str, present: set[str]) -> bool:
    """ "expiry" and "expired" have different stems, which differ in the last letter."""
    return any(
        len(shared := commonprefix((term, other))) > 4
        and len(shared) >= min(len(term), len(other)) - 1
        for other in present
    )


def fix_typos(question: str, vocabulary: Counter[str]) -> str:
    """Replace a word the documents never use with the one they do, if one typo separates them.

    Short words one letter apart are mostly different words, such as "paper" and "pager", so in
    those only swapped letters count as a typo.
    """
    known = {_stem(word) for word in vocabulary}

    def fix(match: re.Match[str]) -> str:
        word = match.group(0).lower()
        if len(word) < 5 or not word.isalpha() or word in STOPWORDS or _stem(word) in known:
            return match.group(0)
        close = [
            other for other in vocabulary if other[0] == word[0] and _one_typo_apart(word, other)
        ]
        return min(close, key=lambda other: (-vocabulary[other], other), default=match.group(0))

    return TOKEN_RE.sub(fix, question)


def _one_typo_apart(left: str, right: str) -> bool:
    """Two neighbours swapped or, in a long word, one letter added, lost, or changed."""
    long = min(len(left), len(right)) > 7
    start = len(commonprefix((left, right)))
    left, right = left[start:], right[start:]
    end = len(commonprefix((left[::-1], right[::-1])))
    left, right = left[: len(left) - end], right[: len(right) - end]
    swapped = len(left) == 2 and left == right[::-1]
    return swapped or (long and max(len(left), len(right)) <= 1)


def split_question(question: str) -> list[str]:
    """ "How long is X, and when does Y?" is two questions, and each needs its own passage."""
    parts = COMPOUND_RE.split(question)
    # "How big is a backup, and how often is it taken?": alone, the second half lost its subject.
    return [
        question if index and REFERS_BACK_RE.search(part) else part
        for index, part in enumerate(parts)
    ]


def last_clause(question: str) -> str:
    """The half that was asked last, without the half that only says what "it" is."""
    return COMPOUND_RE.split(question)[-1]
