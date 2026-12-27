import pytest

from rag_eval_engine.embeddings.hashing import HashingEmbedder
from rag_eval_engine.engine import Engine
from rag_eval_engine.retrieval.hybrid import cosine_similarity
from rag_eval_engine.settings import Settings


@pytest.mark.asyncio
async def test_hash_embedder_is_deterministic_and_normalized() -> None:
    embedder = HashingEmbedder(dim=384)
    left = embedder.embed("Rotate API keys every 90 days")
    right = embedder.embed("Rotate API keys every 90 days")
    other = embedder.embed("Canary deploys receive ten percent of traffic")
    assert left == right
    assert abs(sum(value * value for value in left) - 1.0) < 1e-9
    assert cosine_similarity(left, right) > cosine_similarity(left, other)


@pytest.mark.asyncio
async def test_hybrid_retrieval_returns_transparent_scores(settings: Settings) -> None:
    engine = Engine(settings)
    await engine.start()
    try:
        hits = await engine.retriever.retrieve("How often must Helios API keys be rotated?", k=5)
        assert hits
        assert hits[0].source == "authentication.md"
        for hit in hits:
            assert hit.bm25_score >= 0
            assert -1.0 <= hit.vector_score <= 1.0
            assert hit.rrf_score > 0
            assert hit.rank >= 1
        assert hits[0].rrf_score >= hits[-1].rrf_score
    finally:
        await engine.stop()
