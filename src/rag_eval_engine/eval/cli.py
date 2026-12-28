"""CLI entrypoint for the automated evaluation harness and CI regression gate."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from rag_eval_engine.engine import Engine
from rag_eval_engine.eval.ablation import compare_retrievers
from rag_eval_engine.eval.dataset import load_golden_dataset
from rag_eval_engine.eval.report import render_json, render_markdown
from rag_eval_engine.eval.runner import gate_report, run_evaluation
from rag_eval_engine.logging import configure_logging
from rag_eval_engine.settings import Settings, reset_settings_cache


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag-eval",
        description="Run the RAG evaluation harness and optional regression gate.",
    )
    parser.add_argument("--dataset", type=Path, default=None, help="Path to golden JSONL dataset")
    parser.add_argument("--k", type=int, default=None, help="Retrieval cutoff K")
    parser.add_argument("--min-recall", type=float, default=None)
    parser.add_argument("--min-mrr", type=float, default=None)
    parser.add_argument("--min-ndcg", type=float, default=None)
    parser.add_argument("--min-groundedness", type=float, default=None)
    parser.add_argument("--min-answer-accuracy", type=float, default=None)
    parser.add_argument("--min-refusal-rate", type=float, default=None)
    parser.add_argument(
        "--fail-under",
        action="store_true",
        help="Exit non-zero if metrics fall below the configured thresholds",
    )
    parser.add_argument("--json-out", type=Path, default=Path("reports/eval-latest.json"))
    parser.add_argument("--md-out", type=Path, default=Path("reports/eval-latest.md"))
    parser.add_argument("--quiet", action="store_true", help="Print only the markdown summary")
    return parser


async def _run(args: argparse.Namespace) -> int:
    reset_settings_cache()
    settings = Settings()
    configure_logging(settings.log_level)
    engine = Engine(settings)
    await engine.start()
    try:
        report = await run_evaluation(
            engine,
            settings,
            k=args.k,
            dataset_path=args.dataset,
        )
        examples = load_golden_dataset(args.dataset or settings.resolved_golden_dataset_path)
        report["retrievers"] = await compare_retrievers(engine, examples, k=report["k"])
    finally:
        await engine.stop()

    min_recall = settings.eval_min_recall if args.min_recall is None else args.min_recall
    min_mrr = settings.eval_min_mrr if args.min_mrr is None else args.min_mrr
    min_ndcg = settings.eval_min_ndcg if args.min_ndcg is None else args.min_ndcg
    min_groundedness = (
        settings.eval_min_groundedness if args.min_groundedness is None else args.min_groundedness
    )
    min_answer_accuracy = (
        settings.eval_min_answer_accuracy
        if args.min_answer_accuracy is None
        else args.min_answer_accuracy
    )
    min_refusal_rate = (
        settings.eval_min_refusal_rate if args.min_refusal_rate is None else args.min_refusal_rate
    )
    gate = gate_report(
        report,
        min_recall=min_recall,
        min_mrr=min_mrr,
        min_ndcg=min_ndcg,
        min_groundedness=min_groundedness,
        min_answer_accuracy=min_answer_accuracy,
        min_refusal_rate=min_refusal_rate,
    )
    markdown = render_markdown(report, gate)
    payload = render_json(report, gate)
    print(markdown)
    if not args.quiet:
        print(payload)

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(payload + "\n", encoding="utf-8")
    if args.md_out:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(markdown, encoding="utf-8")

    enforce = args.fail_under or any(
        value is not None
        for value in (
            args.min_recall,
            args.min_mrr,
            args.min_ndcg,
            args.min_groundedness,
            args.min_answer_accuracy,
            args.min_refusal_rate,
        )
    )
    if enforce and not gate["passed"]:
        print("EVAL GATE FAILED", file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return asyncio.run(_run(args))


if __name__ == "__main__":
    raise SystemExit(main())
