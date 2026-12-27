"""OpenAI-compatible and Ollama chat generators with citation-constrained prompts."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

import httpx

from rag_eval_engine.generation.extractive import ExtractiveGenerator
from rag_eval_engine.models import RetrievedChunk

SYSTEM_PROMPT = """You are a grounded retrieval assistant.
Answer ONLY with facts present in the numbered context passages.
Cite every claim with inline markers like [1] or [2] that refer to those passages.
Never invent citation indices. If the context is insufficient, say so and cite the closest passages.
Keep the answer concise and factual."""


def format_context(chunks: list[RetrievedChunk]) -> str:
    blocks = []
    for index, chunk in enumerate(chunks, start=1):
        blocks.append(f"[{index}] ({chunk.source} · {chunk.title})\n{chunk.text}")
    return "\n\n".join(blocks)


def build_user_prompt(query: str, chunks: list[RetrievedChunk]) -> str:
    return f"Question: {query}\n\nContext passages:\n{format_context(chunks)}"


class OpenAIGenerator:
    name = "openai"

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        timeout: float = 60.0,
    ) -> None:
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required for the openai LLM provider")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self._fallback = ExtractiveGenerator()

    async def generate(self, query: str, chunks: list[RetrievedChunk]) -> str:
        if not chunks:
            return await self._fallback.generate(query, chunks)
        payload = {
            "model": self.model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(query, chunks)},
            ],
        }
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(
                f"{self.base_url}/chat/completions", headers=headers, json=payload
            )
            response.raise_for_status()
            data = response.json()
        return str(data["choices"][0]["message"]["content"]).strip()

    async def stream(self, query: str, chunks: list[RetrievedChunk]) -> AsyncIterator[str]:
        if not chunks:
            async for token in self._fallback.stream(query, chunks):
                yield token
            return
        payload = {
            "model": self.model,
            "temperature": 0,
            "stream": True,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(query, chunks)},
            ],
        }
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        async with (
            httpx.AsyncClient(timeout=self.timeout) as client,
            client.stream(
                "POST", f"{self.base_url}/chat/completions", headers=headers, json=payload
            ) as response,
        ):
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    payload_json = json.loads(data)
                except json.JSONDecodeError:
                    continue
                delta = payload_json.get("choices", [{}])[0].get("delta", {}).get("content")
                if delta:
                    yield delta


class OllamaGenerator:
    name = "ollama"

    def __init__(self, *, base_url: str, model: str, timeout: float = 60.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self._fallback = ExtractiveGenerator()

    async def generate(self, query: str, chunks: list[RetrievedChunk]) -> str:
        if not chunks:
            return await self._fallback.generate(query, chunks)
        payload = {
            "model": self.model,
            "stream": False,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(query, chunks)},
            ],
        }
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(f"{self.base_url}/api/chat", json=payload)
            response.raise_for_status()
            data = response.json()
        return str(data.get("message", {}).get("content", "")).strip()

    async def stream(self, query: str, chunks: list[RetrievedChunk]) -> AsyncIterator[str]:
        if not chunks:
            async for token in self._fallback.stream(query, chunks):
                yield token
            return
        payload = {
            "model": self.model,
            "stream": True,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(query, chunks)},
            ],
        }
        async with (
            httpx.AsyncClient(timeout=self.timeout) as client,
            client.stream("POST", f"{self.base_url}/api/chat", json=payload) as response,
        ):
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line:
                    continue
                try:
                    payload_json = json.loads(line)
                except json.JSONDecodeError:
                    continue
                delta = payload_json.get("message", {}).get("content")
                if delta:
                    yield delta
