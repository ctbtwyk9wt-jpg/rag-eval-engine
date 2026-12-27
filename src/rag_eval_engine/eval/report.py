"""Markdown and JSON rendering for evaluation reports."""

from __future__ import annotations

import json
from typing import Any


def render_markdown(report: dict[str, Any], gate: dict[str, Any] | None = None) -> str:
    lines = [
        "# RAG evaluation report",
        "",
        f"- Run ID: `{report['run_id']}`",
        f"- Created: {report['created_at']}",
        f"- Examples: {report['n']}",
        f"- K: {report['k']}",
        f"- Backend: `{report['backend']}`",
        f"- Embeddings: `{report['embedding_provider']}`",
        f"- Generator: `{report['llm_provider']}`",
        "",
        "## Aggregate metrics",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Recall@K | {report['recall_at_k']:.4f} |",
        f"| MRR | {report['mrr']:.4f} |",
        f"| NDCG@K | {report['ndcg_at_k']:.4f} |",
        f"| Citation coverage | {report['citation_coverage']:.4f} |",
        f"| Token groundedness | {report['token_groundedness']:.4f} |",
        f"| Claim groundedness | {report['claim_groundedness']:.4f} |",
        f"| Groundedness | {report['groundedness']:.4f} |",
        f"| Must-include rate | {report['must_include_rate']:.4f} |",
        f"| Citation OK rate | {report['citation_ok_rate']:.4f} |",
        f"| Latency P50 (ms) | {report['latency_p50_ms']:.3f} |",
        f"| Latency P95 (ms) | {report['latency_p95_ms']:.3f} |",
        "",
    ]
    if gate is not None:
        lines.extend(["## Regression gate", ""])
        lines.append("| Check | Value | Threshold | Result |")
        lines.append("| --- | ---: | ---: | --- |")
        for name, check in gate["checks"].items():
            result = "PASS" if check["passed"] else "FAIL"
            lines.append(f"| {name} | {check['value']:.4f} | {check['threshold']:.4f} | {result} |")
        lines.append("")
        lines.append(f"**Gate:** {'PASS' if gate['passed'] else 'FAIL'}")
        lines.append("")
    lines.extend(
        [
            "## Per-example results",
            "",
            "| ID | Recall@K | MRR | NDCG@K | Groundedness | Latency ms |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in report["examples"]:
        lines.append(
            f"| {row['id']} | {row['recall_at_k']:.2f} | {row['mrr']:.2f} | "
            f"{row['ndcg_at_k']:.2f} | {row['groundedness']:.2f} | {row['latency_ms']:.1f} |"
        )
    lines.append("")
    return "\n".join(lines)


def render_json(report: dict[str, Any], gate: dict[str, Any] | None = None) -> str:
    payload = dict(report)
    if gate is not None:
        payload["gate"] = gate
    return json.dumps(payload, indent=2, default=str)
