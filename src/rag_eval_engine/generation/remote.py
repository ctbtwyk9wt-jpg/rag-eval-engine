"""OpenAI-compatible and Ollama chat generators with citation-constrained prompts."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

from rag_eval_engine.generation.extractive import UNSURE, ExtractiveGenerator
from rag_eval_engine.models import RetrievedChunk

# The model says this instead of an answer, and the reader gets the closest passages. Asked to
# apologise in a full sentence, small models put that sentence before right answers too.
NO_ANSWER = "NO ANSWER"
# Three sentences fit with room to spare. Without a limit a small model can repeat itself forever.
MAX_TOKENS = 400
# Settled on evals/dev_dataset.jsonl.
SYSTEM_PROMPT = f"""Answer the question from the numbered passages of a knowledge base, \
in one to three short sentences.

- Use only what the passages say. Copy numbers, units, names, and codes exactly.
- After each fact, put the number of its passage in brackets, like [1].
- If the question has two parts, answer both.
- The title of a passage says which product, plan, region, or date it is about. Use the one the \
question asks about, and the general one if the question names none.
- A passage marked OUTDATED is no longer in force. Use it only for a question about the past.
- The question may use other words than the passages. Answer it if a passage gives the information.
- If no passage gives the information, reply only with: {NO_ANSWER}
- That holds for yes-or-no questions too: if the passages do not mention the thing asked about, do \
not conclude yes or no, reply {NO_ANSWER}."""


def format_context(chunks: list[RetrievedChunk]) -> str:
    blocks = []
    for index, chunk in enumerate(chunks, start=1):
        mark = " · OUTDATED" if chunk.metadata.get("outdated") else ""
        blocks.append(f"[{index}] ({chunk.source} · {chunk.title}{mark})\n{chunk.text}")
    return "\n\n".join(blocks)


def build_user_prompt(query: str, chunks: list[RetrievedChunk]) -> str:
    return f"Question: {query}\n\nContext passages:\n{format_context(chunks)}"


class ChatGenerator:
    """What the chat services share: the prompt, and what happens when there is no answer."""

    url: str
    headers: dict[str, str] = {}

    def __init__(self, *, model: str, timeout: float) -> None:
        self.model = model
        self.timeout = timeout
        self._fallback = ExtractiveGenerator()

    def _payload(self, query: str, chunks: list[RetrievedChunk], *, stream: bool) -> dict[str, Any]:
        return {
            "model": self.model,
            "stream": stream,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(query, chunks)},
            ],
        }

    def _text(self, data: dict[str, Any]) -> str:
        """The text in a whole reply or in one piece of a stream."""
        raise NotImplementedError

    def _was_cut(self, data: dict[str, Any]) -> bool:
        raise NotImplementedError

    async def generate(self, query: str, chunks: list[RetrievedChunk]) -> str:
        if not chunks:
            return await self._fallback.generate(query, chunks)
        payload = self._payload(query, chunks, stream=False)
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(self.url, headers=self.headers, json=payload)
            response.raise_for_status()
        data = response.json()
        answer = self._text(data).strip()
        # Three short sentences fit. An answer that did not is not what was asked for.
        failed = _declines(answer) or self._was_cut(data)
        return self._unsure(query, chunks) if failed else answer

    async def stream(self, query: str, chunks: list[RetrievedChunk]) -> AsyncIterator[str]:
        if not chunks:
            async for token in self._fallback.stream(query, chunks):
                yield token
            return
        # The first words are held back until it is clear that they are an answer.
        held: str | None = ""
        async for piece in self._pieces(self._payload(query, chunks, stream=True)):
            if held is None:
                yield piece
                continue
            held += piece
            if len(held.strip()) > len(NO_ANSWER) and not _declines(held):
                yield held.lstrip()
                held = None
        if held is not None:
            yield self._unsure(query, chunks) if _declines(held) else held.strip()

    async def _pieces(self, payload: dict[str, Any]) -> AsyncIterator[str]:
        async with (
            httpx.AsyncClient(timeout=self.timeout) as client,
            client.stream("POST", self.url, headers=self.headers, json=payload) as response,
        ):
            response.raise_for_status()
            async for line in response.aiter_lines():
                # Ollama sends bare JSON lines, OpenAI sends them as server-sent events.
                try:
                    piece = self._text(json.loads(line.removeprefix("data:")))
                except json.JSONDecodeError:
                    continue
                if piece:
                    yield piece

    def _unsure(self, query: str, chunks: list[RetrievedChunk]) -> str:
        return UNSURE + self._fallback.draft(query, chunks)[0]


def _declines(answer: str) -> bool:
    return not answer.strip() or answer.strip(" \n\"'*").upper().startswith(NO_ANSWER)


class OpenAIGenerator(ChatGenerator):
    name = "openai"

    def __init__(self, *, api_key: str, base_url: str, model: str, timeout: float = 60.0) -> None:
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required for the openai LLM provider")
        super().__init__(model=model, timeout=timeout)
        self.url = f"{base_url.rstrip('/')}/chat/completions"
        self.headers = {"Authorization": f"Bearer {api_key}"}

    def _payload(self, query: str, chunks: list[RetrievedChunk], *, stream: bool) -> dict[str, Any]:
        payload = super()._payload(query, chunks, stream=stream)
        return {**payload, "temperature": 0, "max_tokens": MAX_TOKENS}

    def _was_cut(self, data: dict[str, Any]) -> bool:
        return (data.get("choices") or [{}])[0].get("finish_reason") == "length"

    def _text(self, data: dict[str, Any]) -> str:
        choice = (data.get("choices") or [{}])[0]
        return (choice.get("message") or choice.get("delta") or {}).get("content") or ""


class OllamaGenerator(ChatGenerator):
    name = "ollama"

    def __init__(self, *, base_url: str, model: str, timeout: float = 60.0) -> None:
        super().__init__(model=model, timeout=timeout)
        self.url = f"{base_url.rstrip('/')}/api/chat"

    def _payload(self, query: str, chunks: list[RetrievedChunk], *, stream: bool) -> dict[str, Any]:
        # By default Ollama picks words at random and silently drops a prompt's start if it is long.
        options = {"temperature": 0, "num_ctx": 8192, "num_predict": MAX_TOKENS}
        # Copying a fact needs no reasoning, and without this some models think for a minute first.
        payload = super()._payload(query, chunks, stream=stream)
        return {**payload, "think": False, "options": options}

    def _was_cut(self, data: dict[str, Any]) -> bool:
        return data.get("done_reason") == "length"

    def _text(self, data: dict[str, Any]) -> str:
        return (data.get("message") or {}).get("content") or ""
