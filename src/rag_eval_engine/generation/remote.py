"""OpenAI-compatible and Ollama chat generators with citation-constrained prompts."""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator
from typing import Any

import httpx

from rag_eval_engine.generation.extractive import UNSURE, ExtractiveGenerator
from rag_eval_engine.models import RetrievedChunk

# The model says this instead of an answer, and the reader gets the closest passages. Asked to
# apologise in a full sentence, small models put that sentence before right answers too.
NO_ANSWER = "NO ANSWER"
# Some replies explain what is missing first and end with the marker.
MARKER_RE = re.compile(rf"\s*{NO_ANSWER}\W*$")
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

# Three short lines. A small model sometimes goes on and lists every title.
MAX_REPHRASE_TOKENS = 64
REPHRASE_PROMPT = """People ask a knowledge base questions in their own words. The documents use \
other words: formal and technical ones.
Write three short search queries that would find the answer, in the words such documents use. \
Replace everyday words and figures of speech with technical terms. One query per line, nothing else.

The documents have these titles:
"""
BULLET_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")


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

    def _payload(
        self, system: str, user: str, *, stream: bool = False, limit: int = MAX_TOKENS
    ) -> dict[str, Any]:
        return {
            "model": self.model,
            "stream": stream,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }

    def _text(self, data: dict[str, Any]) -> str:
        """The text in a whole reply or in one piece of a stream."""
        raise NotImplementedError

    def _was_cut(self, data: dict[str, Any]) -> bool:
        raise NotImplementedError

    async def _ask(self, payload: dict[str, Any]) -> dict[str, Any]:
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(self.url, headers=self.headers, json=payload)
            response.raise_for_status()
        return response.json()

    async def rephrase(self, question: str, titles: list[str]) -> list[str]:
        """Up to three searches for the same thing, in the words the documents may use."""
        system = REPHRASE_PROMPT + "\n".join(f"- {title}" for title in titles)
        data = await self._ask(self._payload(system, question, limit=MAX_REPHRASE_TOKENS))
        lines = (BULLET_RE.sub("", line).strip(" \"'") for line in self._text(data).splitlines())
        return [line for line in lines if line][:3]

    async def generate(self, query: str, chunks: list[RetrievedChunk]) -> str:
        if not chunks:
            return await self._fallback.generate(query, chunks)
        data = await self._ask(self._payload(SYSTEM_PROMPT, build_user_prompt(query, chunks)))
        answer = self._text(data).strip()
        # Three short sentences fit. An answer that did not is not what was asked for.
        failed = _declines(answer) or self._was_cut(data)
        return self._unsure(query, chunks) if failed else MARKER_RE.sub("", answer)

    async def stream(self, query: str, chunks: list[RetrievedChunk]) -> AsyncIterator[str]:
        if not chunks:
            async for token in self._fallback.stream(query, chunks):
                yield token
            return
        # The first words are held back until it is clear that they are an answer, and then always
        # the last few, in case they are the marker.
        held, started = "", False
        last = len(NO_ANSWER) + 3
        payload = self._payload(SYSTEM_PROMPT, build_user_prompt(query, chunks), stream=True)
        async for piece in self._pieces(payload):
            held += piece
            if not started and (len(held.strip()) <= len(NO_ANSWER) or _declines(held)):
                continue
            held, started = held if started else held.lstrip(), True
            if len(held) > last:
                yield held[:-last]
                held = held[-last:]
        if not started and _declines(held):
            yield self._unsure(query, chunks)
        else:
            yield MARKER_RE.sub("", held).rstrip()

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

    def _payload(
        self, system: str, user: str, *, stream: bool = False, limit: int = MAX_TOKENS
    ) -> dict[str, Any]:
        payload = super()._payload(system, user, stream=stream)
        return {**payload, "temperature": 0, "max_tokens": limit}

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

    def _payload(
        self, system: str, user: str, *, stream: bool = False, limit: int = MAX_TOKENS
    ) -> dict[str, Any]:
        # By default Ollama picks words at random and silently drops a prompt's start if it is long.
        options = {"temperature": 0, "num_ctx": 8192, "num_predict": limit}
        # Copying a fact needs no reasoning, and without this some models think for a minute first.
        payload = super()._payload(system, user, stream=stream)
        return {**payload, "think": False, "options": options}

    def _was_cut(self, data: dict[str, Any]) -> bool:
        return data.get("done_reason") == "length"

    def _text(self, data: dict[str, Any]) -> str:
        return (data.get("message") or {}).get("content") or ""
