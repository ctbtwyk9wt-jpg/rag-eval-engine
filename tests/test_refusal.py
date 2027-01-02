import pytest

from rag_eval_engine.embeddings.hashing import HashingEmbedder
from rag_eval_engine.engine import Engine
from rag_eval_engine.retrieval.bm25 import BM25Okapi
from rag_eval_engine.settings import Settings
from rag_eval_engine.textutil import share


def test_share_weighs_rare_words_and_forgives_endings() -> None:
    bm25 = BM25Okapi(["Keys rotate every 90 days", "Keys are scoped", "Keys expire"])

    def found(question: str, index: int) -> float:
        rarity = bm25.rarity(question)
        return share(set(rarity), set(bm25.doc_freqs[index]), rarity)

    assert found("How are keys rotated?", 0) == pytest.approx(1.0)
    assert found("How are keys rotated?", 1) < 0.2
    assert found("How tall is Mount Everest?", 0) == 0.0
    assert found("how is it", 0) == 0.0


async def test_the_default_mode_answers_what_it_knows_and_refuses_the_rest() -> None:
    engine = Engine(Settings())
    await engine.start()
    try:
        known = await engine.query("How often must Helios API keys be rotated?", k=5)
        unknown = await engine.query("How tall is Mount Everest?", k=5)
    finally:
        await engine.stop()
    assert "90 days" in known.answer
    assert not known.refused
    assert unknown.refused
    assert unknown.groundedness is None
    assert unknown.citation_verification.hallucinated_indices == []


async def test_the_bar_can_be_turned_off() -> None:
    engine = Engine(Settings(answer_min_confidence=-1))
    await engine.start()
    try:
        assert not (await engine.query("How tall is Mount Everest?", k=5)).refused
    finally:
        await engine.stop()


async def test_changing_the_model_embeds_the_documents_again() -> None:
    class Renamed(HashingEmbedder):
        name = "another"

    engine = Engine(Settings())
    await engine.start()
    try:
        pipeline, folder = engine.ingestion, engine.settings.resolved_sample_docs_dir
        assert all(result.skipped for result in await pipeline.ingest_directory(folder))
        pipeline.embedder = Renamed()
        assert all(result.replaced for result in await pipeline.ingest_directory(folder))
        assert all(result.skipped for result in await pipeline.ingest_directory(folder))
    finally:
        await engine.stop()
