"""Reciprocal Rank Fusion for combining ranked retrieval lists."""

from __future__ import annotations

from collections import defaultdict


def reciprocal_rank_fusion(
    rankings: list[list[str]],
    *,
    k: int = 60,
) -> dict[str, float]:
    """Fuse ranked ID lists with RRF: score(d) = sum_i 1 / (k + rank_i(d))."""
    if k < 1:
        raise ValueError("RRF k must be >= 1")
    fused: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        seen: set[str] = set()
        for rank, item_id in enumerate(ranking, start=1):
            if item_id in seen:
                continue
            seen.add(item_id)
            fused[item_id] += 1.0 / (k + rank)
    return dict(fused)


def rank_ids(scores: dict[str, float]) -> list[str]:
    return [item_id for item_id, _ in sorted(scores.items(), key=lambda item: (-item[1], item[0]))]
