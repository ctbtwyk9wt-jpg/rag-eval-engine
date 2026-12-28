"""The numbers in the README are the numbers the code produces."""

import json
from pathlib import Path

import pytest

from rag_eval_engine.engine import Engine
from rag_eval_engine.eval.ablation import compare_retrievers
from rag_eval_engine.eval.dataset import load_golden_dataset
from rag_eval_engine.eval.runner import run_evaluation
from rag_eval_engine.settings import Settings

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")


def row(label: str) -> list[str]:
    line = next(line for line in README.splitlines() if line.startswith(f"| {label}"))
    return [cell.strip() for cell in line.strip("|").split("|")][1:]


async def test_golden_results(settings: Settings) -> None:
    engine = Engine(settings)
    await engine.start()
    try:
        report = await run_evaluation(engine, settings)
        examples = load_golden_dataset(settings.resolved_golden_dataset_path)
        alone = await compare_retrievers(engine, examples, k=report["k"])
    finally:
        await engine.stop()
    for category in ("lookup", "conflict", "multi", "noisy", "paraphrase"):
        got = report["by_category"][category]
        assert row(category.capitalize()) == [
            str(got["n"]),
            f"{got['recall_at_k']:.2f}",
            f"{got['mrr']:.2f}",
            f"{got['answer_accuracy']:.0%}",
        ]
    spans = {name: (low, high) for name, (low, high) in report["ci95"].items()}
    recall, mrr, right = spans["recall_at_k"], spans["mrr"], spans["answer_correct"]
    assert row("**All answerable**") == [
        f"**{report['n_answerable']}**",
        f"**{report['recall_at_k']:.2f}** ({recall[0]:.2f}–{recall[1]:.2f})",
        f"**{report['mrr']:.2f}** ({mrr[0]:.2f}–{mrr[1]:.2f})",
        f"**{report['answer_accuracy']:.0%}** ({right[0] * 100:.0f}–{right[1]:.0%})",
    ]
    refused = sum(item["refused"] for item in report["examples"] if not item["answerable"])
    assert f"refuses **{refused} of 20**" in README
    assert f"`K = 5` of {report['chunks']} chunks" in README
    hybrid, bm25 = alone["hybrid"]["recall_at_k"], alone["bm25"]["recall_at_k"]
    assert f"Recall is {hybrid:.2f} against {bm25:.2f} here" in README
    assert alone["hybrid"]["recall_at_k"] == report["recall_at_k"]


@pytest.mark.parametrize(
    ("label", "name"), [("BM25 |", "bm25"), ("Hashing vectors", "vector"), ("Hybrid", "hybrid")]
)
def test_scifact_results(label: str, name: str) -> None:
    got = json.loads((ROOT / "evals/scifact.json").read_text())[name]
    low, high = got["ndcg_ci95"]
    assert row(label) == [
        f"{got['ndcg_at_10']:.3f}",
        f"{low:.3f}–{high:.3f}",
        f"{got['recall_at_100']:.3f}",
    ]
