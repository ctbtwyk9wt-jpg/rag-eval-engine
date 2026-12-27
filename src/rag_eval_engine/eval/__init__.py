"""Automated retrieval and groundedness evaluation harness."""

from rag_eval_engine.eval.metrics import mrr, ndcg_at_k, recall_at_k
from rag_eval_engine.eval.runner import run_evaluation

__all__ = ["mrr", "ndcg_at_k", "recall_at_k", "run_evaluation"]
