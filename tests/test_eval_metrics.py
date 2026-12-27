from rag_eval_engine.eval.metrics import mrr, ndcg_at_k, percentile, recall_at_k
from rag_eval_engine.eval.runner import gate_report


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
    gate = gate_report(
        report,
        min_recall=0.75,
        min_mrr=0.6,
        min_ndcg=0.7,
        min_groundedness=0.7,
    )
    assert gate["passed"] is False
    assert gate["checks"]["recall_at_k"]["passed"] is False
    assert gate["checks"]["mrr"]["passed"] is True
