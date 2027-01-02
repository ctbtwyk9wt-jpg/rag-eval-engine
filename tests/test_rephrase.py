"""A question in other words than the documents is searched for in the LLM's words as well."""

import numpy as np
import pytest

from rag_eval_engine.embeddings.hashing import HashingEmbedder
from rag_eval_engine.engine import Engine
from rag_eval_engine.models import Chunk, Document
from rag_eval_engine.retrieval.hybrid import MAX_TITLES, HybridRetriever
from rag_eval_engine.settings import Settings
from rag_eval_engine.store.memory import MemoryStore

DOCS = {
    "Encryption at rest": "Stored prompts are encrypted with AES-256.",
    "Billing": "Overage costs $0.40 per million tokens.",
    "On-call": "One engineer carries the pager for a week.",
    "Webhooks": "Use the event ID to discard duplicates.",
}
PUZZLING = "Could a thief make sense of our stuff?"


class FixedReader:
    """Gives every text the same score, so only its confidence matters."""

    def __init__(self, score: float) -> None:
        self.value = score

    def score(self, question: str, texts: list[str]) -> np.ndarray:
        return np.full(len(texts), self.value)


class Rephraser:
    def __init__(self, *queries: str) -> None:
        self.queries = list(queries)
        self.asked: list[tuple[str, list[str]]] = []

    async def __call__(self, question: str, titles: list[str]) -> list[str]:
        self.asked.append((question, titles))
        return self.queries


async def store_of(docs: dict[str, str], embedder: HashingEmbedder) -> MemoryStore:
    """One chunk per document. IDs run backwards, so that they never agree with the order here."""
    store = MemoryStore()
    for number, (title, text) in enumerate(docs.items()):
        document = Document(
            id=f"d{number}",
            source=title,
            title=title,
            content=text,
            content_hash=title,
            media_type="text/plain",
        )
        chunk = Chunk(
            id=f"c{99 - number}",
            document_id=document.id,
            source=title,
            ordinal=0,
            text=text,
            metadata={"title": title},
            token_count=8,
        )
        chunk.embedding = embedder.embed(chunk.passage)
        await store.upsert_document(document, [chunk])
    return store


async def search(question: str, rephrase: Rephraser | None, reader=None, k: int = 1) -> list[str]:
    embedder = HashingEmbedder()
    store = await store_of(DOCS, embedder)
    retriever = HybridRetriever(store, embedder, reader=reader, rephrase=rephrase)
    return [hit.title for hit in await retriever.retrieve(question, k=k)]


async def test_the_rephrased_question_finds_what_the_original_does_not() -> None:
    assert await search(PUZZLING, None) != ["Encryption at rest"]
    assert await search(PUZZLING, Rephraser("encryption of stored prompts")) == [
        "Encryption at rest"
    ]


async def test_a_wrong_guess_does_not_push_out_a_plain_match() -> None:
    wrong = Rephraser("pager for a week", "one engineer on-call", "engineer pager")
    found = await search("What does overage cost per million tokens?", wrong, k=2)
    assert "Billing" in found


async def test_a_question_the_reader_is_sure_about_is_not_rephrased() -> None:
    sure, unsure = Rephraser("encryption"), Rephraser("encryption")
    await search(PUZZLING, sure, FixedReader(3.0))
    await search(PUZZLING, unsure, FixedReader(-3.0))
    assert sure.asked == []
    assert len(unsure.asked) == 1


async def test_the_llm_sees_the_question_and_the_titles_in_a_stable_order() -> None:
    rephrase = Rephraser()
    await search(PUZZLING, rephrase)
    assert rephrase.asked == [(PUZZLING, sorted(DOCS))]


async def test_each_half_of_a_double_question_is_rephrased_on_its_own() -> None:
    rephrase = Rephraser()
    await search("What does overage cost, and how long does one engineer stay on call?", rephrase)
    assert len(rephrase.asked) == 2


async def test_each_wording_is_embedded_once() -> None:
    """With a hosted embedder every call costs time and money."""
    embedded: list[str] = []

    class Counting(HashingEmbedder):
        def embed(self, text: str) -> list[float]:
            embedded.append(text)
            return super().embed(text)

    store = await store_of(DOCS, HashingEmbedder())
    rephrase = Rephraser("encryption of stored prompts", "AES-256")
    await HybridRetriever(store, Counting(), rephrase=rephrase).retrieve(PUZZLING)
    assert sorted(embedded) == sorted([PUZZLING, *rephrase.queries])


async def test_the_llm_sees_the_closest_titles_of_a_large_collection() -> None:
    docs = {f"Filler {number:02}": "Nothing of interest." for number in range(60)}
    embedder, rephrase = HashingEmbedder(), Rephraser()
    store = await store_of(docs | {"Zebra crossing": "Stripes."}, embedder)
    await HybridRetriever(store, embedder, rephrase=rephrase).retrieve("Which zebra is it?")
    [(_, titles)] = rephrase.asked
    assert len(titles) == MAX_TITLES
    assert "Zebra crossing" in titles


async def test_rephrasing_brings_in_passages_the_store_did_not_offer_at_first() -> None:
    """PostgreSQL hands over only the closest passages for each search."""
    embedder = HashingEmbedder()
    store = await store_of(DOCS, embedder)

    async def candidate_chunks(query: str, vector: list[float], *, limit: int) -> list[Chunk]:
        words = set(query.lower().split())
        return [c for c in await store.list_chunks() if words & set(c.passage.lower().split())]

    store.candidate_chunks = candidate_chunks
    rephrase = Rephraser("stored prompts")
    question = "Could a thief use what we typed per day?"
    plain = await HybridRetriever(store, embedder).retrieve(question, k=4)
    wider = await HybridRetriever(store, embedder, rephrase=rephrase).retrieve(question, k=4)
    assert "Encryption at rest" not in [hit.title for hit in plain]
    assert "Encryption at rest" in [hit.title for hit in wider]


async def test_passages_without_a_shared_word_are_ranked_by_vector_alone() -> None:
    """They used to be ranked by chunk ID too, which said more than the vector did."""
    embedder = HashingEmbedder()
    docs = {"Disks": "Encrypting disks.", "Helmets": "Helmet rules.", "Zoo": "Zebra quotas."}
    hits = await HybridRetriever(await store_of(docs, embedder), embedder).retrieve("cryptic", k=3)
    assert [hit.bm25_score for hit in hits] == [0, 0, 0]
    assert [hit.vector_score for hit in hits] == sorted(
        (hit.vector_score for hit in hits), reverse=True
    )
    assert hits[0].title == "Disks"


@pytest.mark.parametrize(("provider", "expected"), [("ollama", True), ("extractive", False)])
def test_only_an_llm_rephrases(provider: str, expected: bool) -> None:
    engine = Engine(Settings(llm_provider=provider))
    assert (engine.retriever.rephrase is not None) is expected
