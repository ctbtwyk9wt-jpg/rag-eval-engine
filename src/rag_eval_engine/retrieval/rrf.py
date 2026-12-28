"""Reciprocal Rank Fusion for combining ranked retrieval lists."""

from __future__ import annotations

from collections import defaultdict


def reciprocal_rank_fusion(
    rankings: list[list[str]],
    *,
    k: int = 60,
    weights: list[float] | None = None,
) -> dict[str, float]:
    """Fuse ranked ID lists with RRF: score(d) = sum_i w_i / (k + rank_i(d))."""
    if k < 1:
        raise ValueError("RRF k must be >= 1")
    fused: dict[str, float] = defaultdict(float)
    for ranking, weight in zip(rankings, weights or [1.0] * len(rankings), strict=True):
        seen: set[str] = set()
        for rank, item_id in enumerate(ranking, start=1):
            if item_id in seen:
                continue
            seen.add(item_id)
            fused[item_id] += weight / (k + rank)
    return dict(fused)


def rank_ids(scores: dict[str, float]) -> list[str]:
    return [item_id for item_id, _ in sorted(scores.items(), key=lambda item: (-item[1], item[0]))]
