"""Run the golden dataset against the live engine and aggregate metrics."""

from __future__ import annotations

import time
import uuid
from collections.abc import Iterable
from datetime import UTC, datetime
from typing import Any

from rag_eval_engine.engine import Engine
from rag_eval_engine.eval.dataset import load_golden_dataset
from rag_eval_engine.eval.metrics import (
    answer_is_correct,
    bootstrap_ci,
    evidence_scores,
    new_facts_by_rank,
    percentile,
)
from rag_eval_engine.generation.citations import claim_groundedness, token_groundedness
from rag_eval_engine.settings import Settings

RETRIEVAL = ("recall_at_k", "mrr", "ndcg_at_k")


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
        row_k = example.k or eval_k
        scores: dict[str, float | None] = dict.fromkeys(RETRIEVAL)
        answer_correct = answer_shown = None
        refused = result.refused
        if example.answerable:
            found = new_facts_by_rank(result.retrieved, example.evidence)
            exact = evidence_scores(found, len(example.evidence), row_k)
            scores = {name: round(value, 4) for name, value in exact.items()}
            answer_shown = answer_is_correct(
                result.answer, example.must_include, example.must_exclude
            )
            answer_correct = answer_shown and not refused
        row = {
            "id": example.id,
            "category": example.category,
            "query": example.query,
            "k": row_k,
            "answerable": example.answerable,
            "evidence": example.evidence,
            "retrieved_sources": [chunk.source for chunk in result.retrieved],
            **scores,
            "answer_correct": answer_correct,
            "answer_shown": answer_shown,
            "refused": refused,
            "citation_coverage": result.citation_verification.coverage,
            "citation_ok": result.citation_verification.ok,
            "hallucinated_citations": result.citation_verification.hallucinated_indices,
            "token_groundedness": token_groundedness(result.answer, result.retrieved),
            "claim_groundedness": claim_groundedness(result.answer, result.retrieved),
            "groundedness": result.groundedness,
            "latency_ms": round(latency_ms, 3),
            "answer": result.answer,
        }
        rows.append(row)

    answerable = [row for row in rows if row["answerable"]]
    summary = {
        "run_id": uuid.uuid4().hex,
        "created_at": datetime.now(UTC).isoformat(),
        "k": eval_k,
        "n": len(rows),
        "n_answerable": len(answerable),
        "chunks": len(await engine.store.list_chunks()),
        "backend": engine.store.backend_name,
        "embedding_provider": engine.embedder.name,
        "llm_provider": engine.generator.name,
        **_quality(rows),
        "ci95": {
            name: bootstrap_ci([float(row[name]) for row in answerable])
            for name in (*RETRIEVAL, "answer_correct")
        },
        "by_category": {
            category: {
                "n": sum(row["category"] == category for row in rows),
                **_quality([row for row in rows if row["category"] == category]),
            }
            for category in dict.fromkeys(row["category"] for row in rows)
        },
        "citation_coverage": _mean(row["citation_coverage"] for row in rows),
        "token_groundedness": _mean(
            row["token_groundedness"] for row in rows if not row["refused"]
        ),
        "claim_groundedness": _mean(
            row["claim_groundedness"] for row in rows if not row["refused"]
        ),
        "groundedness": _mean(row["groundedness"] for row in rows if not row["refused"]),
        "citation_ok_rate": _mean(1.0 if row["citation_ok"] else 0.0 for row in rows),
        "latency_p50_ms": round(percentile(latencies, 50), 3),
        "latency_p95_ms": round(percentile(latencies, 95), 3),
        "examples": rows,
    }
    await engine.store.save_eval_report(summary)
    for name in (
        "recall_at_k",
        "mrr",
        "groundedness",
        "answer_accuracy",
        "refusal_rate",
        "wrong_reply_rate",
    ):
        if summary[name] is not None:
            engine.metrics.set_gauge(f"rag_eval_{name}", summary[name])
    return summary


def gate_report(
    report: dict[str, Any],
    *,
    min_recall: float,
    min_mrr: float,
    min_ndcg: float,
    min_groundedness: float,
    min_answer_accuracy: float,
    min_refusal_rate: float,
) -> dict[str, Any]:
    thresholds = {
        "recall_at_k": min_recall,
        "mrr": min_mrr,
        "ndcg_at_k": min_ndcg,
        "answer_accuracy": min_answer_accuracy,
        "refusal_rate": min_refusal_rate,
        "groundedness": min_groundedness,
    }
    checks = {
        name: {
            "value": report[name],
            "threshold": threshold,
            "passed": report[name] is not None and report[name] >= threshold,
        }
        for name, threshold in thresholds.items()
    }
    return {"passed": all(item["passed"] for item in checks.values()), "checks": checks}


def _quality(rows: list[dict[str, Any]]) -> dict[str, float | None]:
    """Retrieval and answers are judged on answerable questions, refusals on the rest."""
    answerable = [row for row in rows if row["answerable"]]
    unanswerable = [row for row in rows if not row["answerable"]]
    return {
        **{name: _mean(row[name] for row in answerable) for name in RETRIEVAL},
        "answer_accuracy": _mean(float(row["answer_correct"]) for row in answerable),
        # Also counts a right sentence quoted under "I could not find a clear answer".
        "answer_shown_rate": _mean(float(row["answer_shown"]) for row in answerable),
        "refusal_rate": _mean(float(row["refused"]) for row in unanswerable),
        # Replies that would mislead: a wrong answer, or any answer where there is none.
        "wrong_reply_rate": _mean(
            float(not row["refused"] and not row["answer_correct"]) for row in rows
        ),
    }


def _mean(values: Iterable[float]) -> float | None:
    sequence = list(values)
    return round(sum(sequence) / len(sequence), 4) if sequence else None
