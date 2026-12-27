from rag_eval_engine.ingestion.chunking import chunk_document
from rag_eval_engine.ingestion.loaders import parse_document


def test_chunking_preserves_metadata_and_overlap() -> None:
    content = (
        "# Title\n\n"
        + ("Alpha sentence about retention policy. " * 40)
        + "\n\n## Details\n\n"
        + ("Bravo sentence about deletion windows. " * 40)
    )
    chunks = chunk_document(
        document_id="doc_test",
        source="retention.md",
        title="Retention",
        content=content,
        media_type="text/markdown",
        metadata={"team": "platform"},
        chunk_size=220,
        chunk_overlap=40,
    )
    assert len(chunks) >= 2
    assert all(chunk.metadata["team"] == "platform" for chunk in chunks)
    assert all(chunk.metadata["source"] == "retention.md" for chunk in chunks)
    assert chunks[0].ordinal == 0
    assert chunks[1].ordinal == 1
    overlap = set(chunks[0].text[-40:].split()) & set(chunks[1].text[:80].split())
    assert overlap


def test_json_loader_extracts_content_and_title() -> None:
    parsed = parse_document(
        source="quotas.json",
        raw=(
            '{"title": "Quota catalog", "content": "Starter plan stores 50000 chunks.", '
            '"metadata": {"team": "billing"}}'
        ),
        media_type="application/json",
    )
    assert parsed["title"] == "Quota catalog"
    assert "50000" in parsed["content"]
    assert parsed["metadata"]["team"] == "billing"


def test_markdown_title_from_heading() -> None:
    parsed = parse_document(
        source="auth.md",
        raw="# Authentication\n\nRotate keys every 90 days.",
        media_type="text/markdown",
    )
    assert parsed["title"] == "Authentication"
