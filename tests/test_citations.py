import pytest

from rag_eval_engine.generation.citations import (
    claim_groundedness,
    is_refusal,
    token_groundedness,
    verify_citations,
)
from rag_eval_engine.generation.extractive import ExtractiveGenerator
from rag_eval_engine.models import RetrievedChunk


def _chunk(rank: int, text: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"chk_{rank}",
        document_id="doc_1",
        source="authentication.md",
        title="Authentication",
        ordinal=rank - 1,
        text=text,
        metadata={},
        bm25_score=1.0,
        vector_score=0.8,
        rrf_score=0.03,
        rank=rank,
    )


def test_verify_citations_accepts_valid_indices() -> None:
    chunks = [_chunk(1, "Keys rotate every 90 days."), _chunk(2, "Prefix is hl_live_.")]
    result = verify_citations(
        "API keys rotate every 90 days [1]. Production prefix is hl_live_ [2].", chunks
    )
    assert result.ok
    assert result.hallucinated_indices == []
    assert result.valid_indices == [1, 2]
    assert result.coverage == 1.0


def test_verify_citations_flags_hallucinated_index() -> None:
    chunks = [_chunk(1, "Keys rotate every 90 days.")]
    result = verify_citations("Keys rotate every 90 days [1]. Extra claim [9].", chunks)
    assert not result.ok
    assert result.hallucinated_indices == [9]


def test_groundedness_is_high_for_extractive_overlap() -> None:
    chunks = [_chunk(1, "Helios API keys must be rotated every 90 days.")]
    answer = "Helios API keys must be rotated every 90 days [1]."
    assert token_groundedness(answer, chunks) >= 0.9
    assert claim_groundedness(answer, chunks) == 1.0


async def test_extractive_generator_emits_inline_citations() -> None:
    generator = ExtractiveGenerator()
    chunks = [
        _chunk(1, "Helios API keys must be rotated every 90 days. Production keys use hl_live_."),
        _chunk(2, "Sandbox keys use hl_test_."),
    ]
    answer = await generator.generate("How often must API keys be rotated?", chunks)
    assert "[1]" in answer
    assert "90" in answer


@pytest.mark.parametrize(
    ("answer", "refused"),
    [
        ("The price is not specified in the provided passages [1].", True),
        ("The price is not directly mentioned in the passages.", True),
        ("I could not find a clear answer in the documents.", True),
        ("The passages do not say who signs.", True),
        ("Monthly plans are not refunded [1].", False),
        ("Keys are not given to contractors [1].", False),
        ("Keys rotate every 90 days [1]. The reason is not specified.", False),
    ],
)
def test_declining_is_told_from_answering_in_the_negative(answer: str, refused: bool) -> None:
    assert is_refusal(answer) == refused
