"""Does each half of the hybrid earn its place? Rank the same questions with BM25, vectors, both."""

from __future__ import annotations

from rag_eval_engine.engine import Engine
from rag_eval_engine.eval.dataset import GoldenExample
from rag_eval_engine.eval.metrics import evidence_scores, new_facts_by_rank


async def compare_retrievers(
    engine: Engine, examples: list[GoldenExample], *, k: int
) -> dict[str, dict[str, float]]:
    chunks = await engine.store.list_chunks()
    answerable = [example for example in examples if example.answerable]
    if not chunks or not answerable:
        return {}
    totals: dict[str, dict[str, float]] = {}
    for example in answerable:
        bm25, vector, fused = engine.retriever.score_chunks(example.query, chunks)
        rankings = {
            "bm25": dict(zip((chunk.id for chunk in chunks), bm25, strict=True)),
            "vector": dict(zip((chunk.id for chunk in chunks), vector, strict=True)),
            "hybrid": fused,
        }
        for name, scores in rankings.items():
            top = sorted(chunks, key=lambda chunk: (-scores[chunk.id], chunk.id))[:k]
            found = new_facts_by_rank(top, example.evidence)
            row = totals.setdefault(name, {})
            for metric, value in evidence_scores(found, len(example.evidence), k).items():
                row[metric] = row.get(metric, 0.0) + value / len(answerable)
    return {
        name: {metric: round(value, 4) for metric, value in row.items()}
        for name, row in totals.items()
    }
