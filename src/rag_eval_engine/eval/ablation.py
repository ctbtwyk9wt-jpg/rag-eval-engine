"""Does each half of the hybrid earn its place? Rank the same questions with BM25, vectors, both.

The full pipeline also fixes typos, splits double questions, leaves out superseded documents, and,
with local models, lets the reader reorder the best passages.
"""

from __future__ import annotations

from rag_eval_engine.engine import Engine
from rag_eval_engine.eval.dataset import GoldenExample
from rag_eval_engine.eval.metrics import evidence_scores, new_facts_by_rank
from rag_eval_engine.models import Chunk, RetrievedChunk


async def compare_retrievers(
    engine: Engine, examples: list[GoldenExample], *, k: int
) -> dict[str, dict[str, float]]:
    chunks = await engine.store.list_chunks()
    answerable = [example for example in examples if example.answerable]
    if not chunks or not answerable:
        return {}
    totals: dict[str, dict[str, float]] = {}

    def add(name: str, top: list[Chunk] | list[RetrievedChunk], evidence: list[dict]) -> None:
        row = totals.setdefault(name, {})
        found = new_facts_by_rank(top, evidence)
        for metric, value in evidence_scores(found, len(evidence), k).items():
            row[metric] = row.get(metric, 0.0) + value / len(answerable)

    for example in answerable:
        bm25, vector, fused = engine.retriever.score_chunks(example.query, chunks)
        rankings = {
            "bm25": dict(zip((chunk.id for chunk in chunks), bm25, strict=True)),
            "vector": dict(zip((chunk.id for chunk in chunks), vector, strict=True)),
            "hybrid": dict(zip((chunk.id for chunk in chunks), fused, strict=True)),
        }
        for name, scores in rankings.items():
            top = sorted(chunks, key=lambda chunk: (-scores[chunk.id], chunk.id))[:k]
            add(name, top, example.evidence)
        _, top = await engine.retrieve(example.query, k=k)
        add("full pipeline", top, example.evidence)
    return {
        name: {metric: round(value, 4) for metric, value in row.items()}
        for name, row in totals.items()
    }
