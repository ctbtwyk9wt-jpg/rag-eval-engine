import pytest

from rag_eval_engine.engine import Engine
from rag_eval_engine.settings import Settings


@pytest.mark.asyncio
async def test_content_hash_idempotent_upsert(settings: Settings) -> None:
    engine = Engine(settings)
    await engine.start()
    try:
        first = await engine.ingestion.ingest_payload(
            source="idempotent.md",
            content="# Idempotent\n\nThe same payload should skip re-embedding.",
            media_type="text/markdown",
        )
        second = await engine.ingestion.ingest_payload(
            source="idempotent.md",
            content="# Idempotent\n\nThe same payload should skip re-embedding.",
            media_type="text/markdown",
        )
        third = await engine.ingestion.ingest_payload(
            source="idempotent.md",
            content="# Idempotent\n\nUpdated payload replaces chunks.",
            media_type="text/markdown",
        )
        assert first.created is True
        assert second.skipped is True
        assert third.replaced is True
        document = await engine.store.get_by_source("idempotent.md")
        assert document is not None
        assert "Updated payload" in document.content
    finally:
        await engine.stop()
