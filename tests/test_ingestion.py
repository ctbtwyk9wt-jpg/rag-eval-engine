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


@pytest.mark.parametrize(
    ("content", "metadata", "outdated"),
    [
        ("# Rules\n\nStatus: superseded by the 2026 rules.\n\nKeys last a year.", {}, True),
        ("# Rules\n\n**Status:** Deprecated\n\nKeys last a year.", {}, True),
        ("# Rules\n\nStatus: active\n\nKeys last a year.", {}, False),
        ("# Fleet\n\nTwo servers.\n\n## Server A\n\nStatus: retired in May.", {}, False),
        ("# Rules\n\nKeys last a year.", {"outdated": True}, True),
    ],
)
async def test_superseded_documents_are_marked(
    settings: Settings, content: str, metadata: dict, outdated: bool
) -> None:
    engine = Engine(settings)
    result = await engine.ingestion.ingest_payload(
        source="rules.md", content=content, media_type="text/markdown", metadata=metadata
    )
    chunks = await engine.store.list_chunks(result.document.id)
    assert {chunk.metadata["outdated"] for chunk in chunks} == {outdated}
