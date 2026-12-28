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
    for category in ("lookup", "noisy", "multi", "conflict", "paraphrase"):
        got = report["by_category"][category]
        assert row(category.capitalize())[:3] == [
            str(got["n"]),
            f"{got['recall_at_k']:.0%}",
            f"{got['answer_accuracy']:.0%}",
        ]
    refused = sum(item["refused"] for item in report["examples"] if not item["answerable"])
    for label, value in {
        "Needed passage found": f"{report['recall_at_k']:.0%}",
        "Correct answers": f"{report['answer_accuracy']:.0%}",
        "Says so when there is no answer": f"{refused} of 20",
        "Wrong or made-up replies": f"{report['wrong_reply_rate']:.0%}",
    }.items():
        assert row(label)[1] == value
    assert f"`K = 5` of {report['chunks']} chunks" in README
    assert alone["hybrid"]["recall_at_k"] == report["recall_at_k"]


@pytest.mark.parametrize(
    ("label", "name"),
    [
        ("BM25 |", "bm25"),
        ("Hashing vectors", "vector_hash"),
        ("Hybrid, default", "hybrid_hash"),
        ("Local vectors", "vector_local"),
        ("Hybrid, local |", "hybrid_local"),
        ("Hybrid, local, with the reader", "hybrid_local_reader"),
    ],
)
def test_scifact_results(label: str, name: str) -> None:
    got = json.loads((ROOT / "evals/scifact.json").read_text())[name]
    low, high = got["ndcg_ci95"]
    assert row(label) == [
        f"{got['ndcg_at_10']:.3f}",
        f"{low:.3f}–{high:.3f}",
        f"{got['recall_at_100']:.3f}",
    ]
