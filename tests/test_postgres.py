"""Needs a PostgreSQL with pgvector that may be written to: set TEST_DATABASE_URL."""

import os

import pytest

from rag_eval_engine.engine import Engine
from rag_eval_engine.settings import Settings

URL = os.environ.get("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL is not set")


async def test_words_alone_find_the_passage() -> None:
    engine = Engine(Settings(backend="postgres", database_url=URL))
    await engine.start()
    try:
        nowhere = [0.0] * 383 + [1.0]
        found = await engine.store.candidate_chunks(
            "How often must Helios API keys be rotated?", nowhere, limit=3
        )
        nothing = await engine.store.candidate_chunks("How is it?", nowhere, limit=3)
        result = await engine.query("How often must Helios API keys be rotated?", k=5)
    finally:
        await engine.stop()
    assert any("rotated every 90 days" in chunk.text for chunk in found)
    assert len(nothing) == 3
    assert "90 days" in result.answer
