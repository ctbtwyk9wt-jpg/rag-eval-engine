import math
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from rag_eval_engine.eval.dataset import GoldenExample
from rag_eval_engine.eval.metrics import (
    answer_is_correct,
    bootstrap_ci,
    contains_term,
    evidence_scores,
    mrr,
    ndcg_at_k,
    new_facts_by_rank,
    percentile,
    recall_at_k,
)
from rag_eval_engine.eval.runner import gate_report
from rag_eval_engine.generation.citations import is_refusal


def test_recall_mrr_ndcg_math() -> None:
    retrieved = ["auth.md", "billing.md", "slos.md"]
    relevant = ["auth.md", "rbac.md"]
    assert recall_at_k(retrieved, relevant, 3) == 0.5
    assert mrr(retrieved, relevant) == 1.0
    assert mrr(["billing.md", "auth.md"], relevant) == 0.5
    assert ndcg_at_k(["auth.md", "rbac.md"], relevant, 2) == 1.0
    assert ndcg_at_k(["billing.md", "auth.md"], ["auth.md"], 2) < 1.0


def test_percentile_interpolates() -> None:
    values = [10.0, 20.0, 30.0, 40.0]
    assert percentile(values, 50) == 25.0
    assert percentile(values, 0) == 10.0
    assert percentile(values, 100) == 40.0


def test_gate_report_fails_below_threshold() -> None:
    report = {"recall_at_k": 0.5, "mrr": 0.9, "ndcg_at_k": 0.9, "groundedness": 0.9}
    report["answer_accuracy"] = 0.5
    report["refusal_rate"] = 0.5
    gate = gate_report(
        report,
        min_recall=0.75,
        min_mrr=0.6,
        min_ndcg=0.7,
        min_groundedness=0.7,
        min_answer_accuracy=0.4,
        min_refusal_rate=0.4,
    )
    assert gate["passed"] is False
    assert gate["checks"]["recall_at_k"]["passed"] is False
    assert gate["checks"]["mrr"]["passed"] is True


def test_evidence_is_judged_by_quote_not_by_file() -> None:
    evidence = [{"a.md": "every 90 days"}, {"b.md": "within 5 minutes", "c.md": "five minutes"}]
    ranked = [
        SimpleNamespace(source="a.md", text="Right file, wrong passage."),
        SimpleNamespace(source="c.md", text="Within five minutes."),
        SimpleNamespace(source="b.md", text="The same fact again: within 5 minutes."),
        SimpleNamespace(source="a.md", text="Rotate every 90 days."),
    ]
    found = new_facts_by_rank(ranked, evidence)
    assert found == [set(), {1}, set(), {0}]
    scores = evidence_scores(found, 2, k=3)
    assert scores["recall_at_k"] == 0.5
    assert scores["mrr"] == 0.5
    ideal = 1 + 1 / math.log2(3)
    assert scores["ndcg_at_k"] == pytest.approx((1 / math.log2(3)) / ideal)
    assert evidence_scores([{0, 1}], 2, k=5)["ndcg_at_k"] == 1.0


def test_numbers_match_whole() -> None:
    assert contains_term("Rejected after 5 minutes.", "5 minutes")
    assert not contains_term("Rejected after 15 minutes.", "5 minutes")
    assert not contains_term("A budget of 1,120 requests", "120")
    assert not contains_term("Set to 99.95 percent", "99.9")
    assert contains_term("Probe `/ready` first", "/ready")


def test_stating_both_the_old_and_the_new_value_is_wrong() -> None:
    assert answer_is_correct("Every 90 days.", ["90 days"], ["180 days"])
    assert not answer_is_correct("Every 90 days, or every 180 days.", ["90 days"], ["180 days"])
    assert answer_is_correct("Viewers can read.", [["viewer", "viewers"]], [])


def test_refusals() -> None:
    assert is_refusal("I could not find supporting passages in the knowledge base.")
    assert is_refusal("The context does not mention a phone number [1].")
    assert not is_refusal("Helios returns HTTP 429 [1].")


def test_bootstrap_interval_contains_the_mean_and_repeats() -> None:
    values = [1.0] * 60 + [0.0] * 40
    low, high = bootstrap_ci(values)
    assert low < 0.6 < high
    assert bootstrap_ci(values) == [low, high]


def test_an_old_format_dataset_is_rejected() -> None:
    old = {"id": "q", "query": "?", "relevant_sources": ["a.md"], "must_include": ["90"]}
    with pytest.raises(ValidationError):
        GoldenExample.model_validate(old)
