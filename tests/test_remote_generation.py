"""The chat services, without calling one: what is sent, and what is made of the reply."""

import json
from functools import partial

import httpx
import pytest

from rag_eval_engine.generation import remote
from rag_eval_engine.generation.citations import is_refusal
from rag_eval_engine.models import RetrievedChunk


def chunk(text: str, **metadata: object) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="c",
        document_id="d",
        source="keys.md",
        title="Keys",
        ordinal=0,
        text=text,
        metadata=metadata,
        bm25_score=1,
        vector_score=1,
        rrf_score=1,
        rank=1,
    )


CHUNKS = [chunk("Keys rotate every 90 days."), chunk("Keys rotated yearly.", outdated=True)]
SERVICES = {
    "openai": remote.OpenAIGenerator(api_key="k", base_url="http://test/v1", model="m"),
    "ollama": remote.OllamaGenerator(base_url="http://test", model="m"),
}


def whole(service: str, text: str) -> str:
    message = {"message": {"content": text}}
    return json.dumps({"choices": [message]} if service == "openai" else message)


def streamed(service: str, text: str) -> str:
    pieces = [text[i : i + 3] for i in range(0, len(text), 3)]
    if service == "ollama":
        return "\n".join(json.dumps({"message": {"content": piece}}) for piece in pieces)
    events = [json.dumps({"choices": [{"delta": {"content": piece}}]}) for piece in pieces]
    return "\n\n".join(f"data: {event}" for event in [*events, "[DONE]"])


@pytest.fixture(params=SERVICES)
def ask(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch):
    service = request.param

    async def run(reply: str) -> tuple[str, str, dict]:
        """The answer whole, the answer streamed, and the last request."""
        sent: list[dict] = []

        def handler(call: httpx.Request) -> httpx.Response:
            sent.append(json.loads(call.content))
            form = streamed if sent[-1]["stream"] else whole
            return httpx.Response(200, text=form(service, reply))

        client = partial(httpx.AsyncClient, transport=httpx.MockTransport(handler))
        monkeypatch.setattr(remote.httpx, "AsyncClient", client)
        generator = SERVICES[service]
        answer = await generator.generate("How often do keys rotate?", CHUNKS)
        pieces = [piece async for piece in generator.stream("How often do keys rotate?", CHUNKS)]
        return answer, "".join(pieces), sent[-1]

    return run


async def test_an_answer_arrives_as_it_was_written(ask) -> None:
    for reply in ("Every 90 days [1].", "No.", "Not yearly: every 90 days [1]."):
        answer, pieces, _ = await ask(reply)
        assert answer == pieces == reply


async def test_no_answer_becomes_the_closest_passage(ask) -> None:
    for reply in ("NO ANSWER", "No answer.", ""):
        answer, pieces, _ = await ask(reply)
        assert answer == pieces
        assert is_refusal(answer) and "90 days [1]" in answer
        assert "NO ANSWER" not in answer


async def test_the_model_is_told_what_is_outdated_and_nothing_is_random(ask) -> None:
    _, _, sent = await ask("Every 90 days [1].")
    passages = sent["messages"][1]["content"]
    assert passages.count("OUTDATED") == 1
    assert "Keys · OUTDATED)\nKeys rotated yearly." in passages
    assert sent.get("temperature", sent.get("options", {}).get("temperature")) == 0
