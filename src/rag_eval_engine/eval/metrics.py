"""Retrieval and ranking metrics used by the evaluation harness."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import Protocol

import numpy as np


def recall_at_k(retrieved_ids: Sequence[str], relevant_ids: Sequence[str], k: int) -> float:
    if not relevant_ids:
        return 0.0
    top = list(retrieved_ids)[:k]
    hits = {item for item in top if item in set(relevant_ids)}
    return len(hits) / len(set(relevant_ids))


def mrr(retrieved_ids: Sequence[str], relevant_ids: Sequence[str]) -> float:
    relevant = set(relevant_ids)
    for rank, item in enumerate(retrieved_ids, start=1):
        if item in relevant:
            return 1.0 / rank
    return 0.0


def dcg_at_k(relevances: Sequence[float], k: int) -> float:
    score = 0.0
    for index, relevance in enumerate(list(relevances)[:k], start=1):
        score += (2**relevance - 1) / math.log2(index + 1)
    return score


def ndcg_at_k(retrieved_ids: Sequence[str], relevant_ids: Sequence[str], k: int) -> float:
    relevant = set(relevant_ids)
    gains = [1.0 if item in relevant else 0.0 for item in list(retrieved_ids)[:k]]
    ideal = [1.0] * min(len(relevant), k)
    ideal_dcg = dcg_at_k(ideal, k)
    if ideal_dcg == 0:
        return 0.0
    return dcg_at_k(gains, k) / ideal_dcg


class HasText(Protocol):
    source: str
    text: str


def new_facts_by_rank(
    chunks: Sequence[HasText], evidence: Sequence[dict[str, str]]
) -> list[set[int]]:
    """For each ranked chunk, the facts it contains that no earlier chunk did."""
    seen: set[int] = set()
    ranked: list[set[int]] = []
    for chunk in chunks:
        found = {
            index
            for index, fact in enumerate(evidence)
            if chunk.source in fact and fact[chunk.source] in chunk.text
        }
        ranked.append(found - seen)
        seen |= found
    return ranked


def evidence_scores(found: Sequence[set[int]], facts: int, k: int) -> dict[str, float]:
    """Recall, MRR and NDCG where the unit is a needed fact, not a file name."""
    top = list(found)[:k]
    first = next((rank for rank, new in enumerate(top, start=1) if new), None)
    gain = sum(len(new) / math.log2(rank + 1) for rank, new in enumerate(top, start=1))
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(facts, k) + 1))
    return {
        "recall_at_k": sum(len(new) for new in top) / facts,
        "mrr": 1 / first if first else 0.0,
        # One chunk may hold two facts, which beats the one-fact-per-chunk ideal.
        "ndcg_at_k": min(gain / ideal, 1.0),
    }


def contains_term(text: str, term: str) -> bool:
    """Whole-term match: "5 minutes" is not in "15 minutes", nor "30" in "30.5"."""
    pattern = rf"(?<!\w)(?<!\d[.,]){re.escape(term)}(?!\w)(?![.,]\d)"
    return re.search(pattern, " ".join(text.split()), re.IGNORECASE) is not None


def answer_is_correct(
    answer: str, must_include: Sequence[str | list[str]], must_exclude: Sequence[str]
) -> bool:
    """Every expected value is stated and no competing one is."""
    for term in must_include:
        options = [term] if isinstance(term, str) else term
        if not any(contains_term(answer, option) for option in options):
            return False
    return not any(contains_term(answer, term) for term in must_exclude)


def bootstrap_ci(values: Sequence[float], *, draws: int = 2000, seed: int = 0) -> list[float]:
    """95% interval for the mean, resampling questions."""
    if not values:
        return [0.0, 0.0]
    sample = np.asarray(values, dtype=np.float64)
    picks = np.random.default_rng(seed).integers(0, len(sample), size=(draws, len(sample)))
    low, high = np.percentile(sample[picks].mean(axis=1), [2.5, 97.5])
    return [round(float(low), 4), round(float(high), 4)]


def percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (len(ordered) - 1) * (pct / 100.0)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return float(ordered[low])
    weight = rank - low
    return float(ordered[low] * (1 - weight) + ordered[high] * weight)
