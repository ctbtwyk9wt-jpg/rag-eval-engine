from pathlib import Path

import pytest

from rag_eval_engine.engine import Engine
from rag_eval_engine.eval.runner import gate_report, run_evaluation
from rag_eval_engine.settings import Settings
from rag_eval_engine.textutil import split_question


def test_double_questions_are_split_and_others_are_not() -> None:
    assert split_question("How long is X, and when does Y end?") == [
        "How long is X",
        "when does Y end?",
    ]
    assert split_question("What are the size and overlap?") == ["What are the size and overlap?"]


class TestWithModels:
    """Needs the ``local`` extra; the first run downloads two models."""

    @pytest.fixture(autouse=True)
    def _models(self) -> None:
        pytest.importorskip("onnxruntime")

    async def test_double_question_gets_both_halves(self) -> None:
        engine = Engine(Settings(embedding_provider="local"))
        await engine.start()
        try:
            both = await engine.query(
                "How many files fit in one request, and how many queries fit in one batch job?", k=5
            )
            half = await engine.query(
                "How many files fit in one request, and who won the 2022 World Cup?", k=5
            )
            unknown = await engine.query("How tall is Mount Everest?", k=5)
        finally:
            await engine.stop()
        assert "100 files" in both.answer and "100,000 queries" in both.answer
        assert not both.refused
        assert half.refused and "100 files" in half.answer
        assert unknown.refused

    async def test_quality_matches_the_readme(self) -> None:
        settings = Settings(embedding_provider="local")
        engine = Engine(settings)
        await engine.start()
        try:
            report = await run_evaluation(engine, settings)
        finally:
            await engine.stop()
        gate = gate_report(
            report,
            min_recall=0.83,
            min_mrr=0.745,
            min_ndcg=0.76,
            min_answer_accuracy=0.505,
            min_refusal_rate=0.78,
            min_groundedness=0.95,
        )
        assert gate["passed"], gate
        readme = (Path(__file__).parents[1] / "README.md").read_text(encoding="utf-8")
        refused = sum(row["refused"] for row in report["examples"] if not row["answerable"])
        for label, value in {
            "Needed passage found": f"{report['recall_at_k']:.0%}",
            "Correct answers": f"{report['answer_accuracy']:.0%}",
            "Says so when there is no answer": f"{refused} of 20",
            "Wrong or made-up replies": f"{report['wrong_reply_rate']:.0%}",
        }.items():
            line = next(line for line in readme.splitlines() if line.startswith(f"| {label}"))
            assert line.split("|")[-2].strip(" *") == value
        for category, got in report["by_category"].items():
            if category != "unanswerable":
                prefix = f"| {category.capitalize()}:"
                line = next(line for line in readme.splitlines() if line.startswith(prefix))
                cells = [cell.strip() for cell in line.split("|")[-3:-1]]
                assert cells == [f"{got['recall_at_k']:.0%}", f"{got['answer_accuracy']:.0%}"]
