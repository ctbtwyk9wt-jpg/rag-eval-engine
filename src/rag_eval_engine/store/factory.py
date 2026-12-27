"""Construct the configured document store."""

from __future__ import annotations

from rag_eval_engine.settings import Settings
from rag_eval_engine.store.base import DocumentStore
from rag_eval_engine.store.memory import MemoryStore
from rag_eval_engine.store.postgres import PostgresStore


def build_store(settings: Settings) -> DocumentStore:
    if settings.backend == "postgres":
        return PostgresStore(settings)
    return MemoryStore()
