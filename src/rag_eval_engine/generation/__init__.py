"""Grounded generation, citation formatting, and verification."""

from rag_eval_engine.generation.citations import verify_citations
from rag_eval_engine.generation.factory import build_generator

__all__ = ["build_generator", "verify_citations"]
