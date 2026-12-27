"""Run the golden dataset against the live engine and aggregate metrics."""

from __future__ import annotations

import time
import uuid
from datetime import UTC, datetime
from typing import Any

from rag_eval_engine.engine import Engine
from rag_eval_engine.eval.dataset import GoldenExample, load_golden_dataset
from rag_eval_engine.eval.metrics import mrr, ndcg_at_k, percentile, recall_at_k
from rag_eval_engine.generation.citations import claim_groundedness, token_groundedness
from rag_eval_engine.settings import Settings


async def run_evaluation(
    engine: Engine,
    settings: Settings,
    *,
    k: int | None = None,
    dataset_path=None,
) -> dict[str, Any]:
    path = dataset_path or settings.resolved_golden_dataset_path
    examples = load_golden_dataset(path)
    eval_k = k or settings.eval_k
    rows: list[dict[str, Any]] = []
    latencies: list[float] = []

    for example in examples:
        started = time.perf_counter()
        result = await engine.query(example.query, k=example.k or eval_k)
        latency_ms = (time.perf_counter() - started) * 1000
        latencies.append(latency_ms)
        retrieved_sources = _unique_sources(result.retrieved)
        relevant = example.relevant_sources
        row = {
            "id": example.id,
            "query": example.query,
            "k": example.k or eval_k,
            "relevant_sources": relevant,
            "retrieved_sources": retrieved_sources,
            "recall_at_k": round(recall_at_k(retrieved_sources, relevant, example.k or eval_k), 4),
            "mrr": round(mrr(retrieved_sources, relevant), 4),
            "ndcg_at_k": round(ndcg_at_k(retrieved_sources, relevant, example.k or eval_k), 4),
            "citation_coverage": result.citation_verification.coverage,
            "citation_ok": result.citation_verification.ok,
            "hallucinated_citations": result.citation_verification.hallucinated_indices,
            "token_groundedness": token_groundedness(result.answer, result.retrieved),
            "claim_groundedness": claim_groundedness(result.answer, result.retrieved),
            "groundedness": result.groundedness,
            "must_include_hit": _must_include_hit(result.answer, example),
            "latency_ms": round(latency_ms, 3),
            "answer": result.answer,
        }
        rows.append(row)

    summary = {
        "run_id": uuid.uuid4().hex,
        "created_at": datetime.now(UTC).isoformat(),
        "k": eval_k,
        "n": len(rows),
        "backend": engine.store.backend_name,
        "embedding_provider": engine.embedder.name,
        "llm_provider": engine.generator.name,
        "recall_at_k": _mean(row["recall_at_k"] for row in rows),
        "mrr": _mean(row["mrr"] for row in rows),
        "ndcg_at_k": _mean(row["ndcg_at_k"] for row in rows),
        "citation_coverage": _mean(row["citation_coverage"] for row in rows),
        "token_groundedness": _mean(row["token_groundedness"] for row in rows),
        "claim_groundedness": _mean(row["claim_groundedness"] for row in rows),
        "groundedness": _mean(row["groundedness"] for row in rows),
        "must_include_rate": _mean(1.0 if row["must_include_hit"] else 0.0 for row in rows),
        "citation_ok_rate": _mean(1.0 if row["citation_ok"] else 0.0 for row in rows),
        "latency_p50_ms": round(percentile(latencies, 50), 3),
        "latency_p95_ms": round(percentile(latencies, 95), 3),
        "examples": rows,
    }
    await engine.store.save_eval_report(summary)
    engine.metrics.set_gauge("rag_eval_recall_at_k", summary["recall_at_k"])
    engine.metrics.set_gauge("rag_eval_mrr", summary["mrr"])
    engine.metrics.set_gauge("rag_eval_groundedness", summary["groundedness"])
    return summary


def gate_report(
    report: dict[str, Any],
    *,
    min_recall: float,
    min_mrr: float,
    min_ndcg: float,
    min_groundedness: float,
) -> dict[str, Any]:
    checks = {
        "recall_at_k": {
            "value": report["recall_at_k"],
            "threshold": min_recall,
            "passed": report["recall_at_k"] >= min_recall,
        },
        "mrr": {
            "value": report["mrr"],
            "threshold": min_mrr,
            "passed": report["mrr"] >= min_mrr,
        },
        "ndcg_at_k": {
            "value": report["ndcg_at_k"],
            "threshold": min_ndcg,
            "passed": report["ndcg_at_k"] >= min_ndcg,
        },
        "groundedness": {
            "value": report["groundedness"],
            "threshold": min_groundedness,
            "passed": report["groundedness"] >= min_groundedness,
        },
    }
    passed = all(item["passed"] for item in checks.values())
    return {"passed": passed, "checks": checks}


def _unique_sources(retrieved) -> list[str]:  # type: ignore[no-untyped-def]
    seen: list[str] = []
    for chunk in retrieved:
        if chunk.source not in seen:
            seen.append(chunk.source)
    return seen


def _must_include_hit(answer: str, example: GoldenExample) -> bool:
    if not example.must_include:
        return True
    lowered = answer.lower()
    return all(needle.lower() in lowered for needle in example.must_include)


def _mean(values) -> float:  # type: ignore[no-untyped-def]
    sequence = list(values)
    if not sequence:
        return 0.0
    return round(sum(sequence) / len(sequence), 4)
