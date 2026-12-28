"""Markdown and JSON rendering for evaluation reports."""

from __future__ import annotations

import json
from typing import Any

METRICS = {
    "recall_at_k": "Recall@K",
    "mrr": "MRR",
    "ndcg_at_k": "NDCG@K",
    "answer_accuracy": "Answers correct",
    "answer_shown_rate": "Right answer shown, sure or not",
    "refusal_rate": "Refusals when there is no answer",
    "wrong_reply_rate": "Wrong or made-up replies",
}


def render_markdown(report: dict[str, Any], gate: dict[str, Any] | None = None) -> str:
    ci = report["ci95"]
    lines = [
        "# RAG evaluation report",
        "",
        f"- Run ID: `{report['run_id']}`",
        f"- Created: {report['created_at']}",
        f"- Questions: {report['n']}, of which {report['n_answerable']} have an answer",
        f"- K: {report['k']} of {report['chunks']} chunks",
        f"- Backend: `{report['backend']}`",
        f"- Embeddings: `{report['embedding_provider']}`",
        f"- Generator: `{report['llm_provider']}`",
        "",
        "## Aggregate metrics",
        "",
        "| Metric | Value | 95% CI |",
        "| --- | ---: | --- |",
    ]
    for name, label in METRICS.items():
        low_high = ci.get("answer_correct" if name == "answer_accuracy" else name)
        interval = f"{low_high[0]:.2f}–{low_high[1]:.2f}" if low_high else ""
        lines.append(f"| {label} | {_score(report[name])} | {interval} |")
    lines += [
        f"| Groundedness | {_score(report['groundedness'])} | |",
        f"| Citation OK rate | {_score(report['citation_ok_rate'])} | |",
        f"| Latency P50 (ms) | {report['latency_p50_ms']:.3f} | |",
        f"| Latency P95 (ms) | {report['latency_p95_ms']:.3f} | |",
        "",
        "## By question type",
        "",
        "| Type | Questions | " + " | ".join(METRICS.values()) + " |",
        "| --- | ---: |" + " ---: |" * len(METRICS),
    ]
    for category, row in report["by_category"].items():
        cells = " | ".join(_score(row[name]) for name in METRICS)
        lines.append(f"| {category} | {row['n']} | {cells} |")
    lines.append("")
    if report.get("retrievers"):
        lines += [
            "## What each retriever does alone",
            "",
            "| Retriever | Recall@K | MRR | NDCG@K |",
            "| --- | ---: | ---: | ---: |",
        ]
        for name, row in report["retrievers"].items():
            cells = " | ".join(_score(row[key]) for key in ("recall_at_k", "mrr", "ndcg_at_k"))
            lines.append(f"| {name} | {cells} |")
        lines.append("")
    if gate is not None:
        lines.extend(["## Regression gate", ""])
        lines.append("| Check | Value | Threshold | Result |")
        lines.append("| --- | ---: | ---: | --- |")
        for name, check in gate["checks"].items():
            result = "PASS" if check["passed"] else "FAIL"
            lines.append(
                f"| {name} | {_score(check['value'])} | {check['threshold']:.4f} | {result} |"
            )
        lines.append("")
        lines.append(f"**Gate:** {'PASS' if gate['passed'] else 'FAIL'}")
        lines.append("")
    lines.extend(
        [
            "## Per-example results",
            "",
            "| ID | Type | Recall@K | MRR | NDCG@K | Right | Latency ms |",
            "| --- | --- | ---: | ---: | ---: | --- | ---: |",
        ]
    )
    for row in report["examples"]:
        right = row["answer_correct"] if row["answerable"] else row["refused"]
        cells = " | ".join(_score(row[key]) for key in ("recall_at_k", "mrr", "ndcg_at_k"))
        lines.append(
            f"| {row['id']} | {row['category']} | {cells} | {'yes' if right else 'no'} "
            f"| {row['latency_ms']:.1f} |"
        )
    lines.append("")
    return "\n".join(lines)


def _score(value: float | None) -> str:
    return "–" if value is None else f"{value:.4f}"


def render_json(report: dict[str, Any], gate: dict[str, Any] | None = None) -> str:
    payload = dict(report)
    if gate is not None:
        payload["gate"] = gate
    return json.dumps(payload, indent=2, default=str)
