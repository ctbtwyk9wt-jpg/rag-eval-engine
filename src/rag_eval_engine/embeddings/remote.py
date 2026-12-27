"""OpenAI-compatible and Ollama embedding clients."""

from __future__ import annotations

import httpx
import numpy as np

from rag_eval_engine.embeddings.hashing import HashingEmbedder


def _l2_normalize(vector: list[float]) -> list[float]:
    array = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(array))
    if norm > 0:
        array = array / norm
    return array.tolist()


class OpenAIEmbedder:
    name = "openai"

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        dim: int,
        timeout: float = 30.0,
    ) -> None:
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required for the openai embedding provider")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.dim = dim
        self.timeout = timeout

    def embed(self, text: str) -> list[float]:
        return self.embed_many([text])[0]

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload = {"model": self.model, "input": texts}
        with httpx.Client(timeout=self.timeout) as client:
            response = client.post(f"{self.base_url}/embeddings", headers=headers, json=payload)
            response.raise_for_status()
            data = response.json()["data"]
        ordered = sorted(data, key=lambda item: item["index"])
        vectors = [_l2_normalize(item["embedding"]) for item in ordered]
        self.dim = len(vectors[0]) if vectors else self.dim
        return vectors


class OllamaEmbedder:
    name = "ollama"

    def __init__(self, *, base_url: str, model: str, dim: int, timeout: float = 30.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.dim = dim
        self.timeout = timeout

    def embed(self, text: str) -> list[float]:
        return self.embed_many([text])[0]

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        with httpx.Client(timeout=self.timeout) as client:
            for text in texts:
                response = client.post(
                    f"{self.base_url}/api/embeddings",
                    json={"model": self.model, "prompt": text},
                )
                response.raise_for_status()
                embedding = response.json().get("embedding")
                if not embedding:
                    raise RuntimeError("Ollama embeddings response missing 'embedding'")
                vectors.append(_l2_normalize(embedding))
        if vectors:
            self.dim = len(vectors[0])
        return vectors


class FallbackEmbedder:
    """Wrap a remote embedder and fall back to hashing if the remote call fails."""

    def __init__(self, primary: OpenAIEmbedder | OllamaEmbedder, fallback: HashingEmbedder) -> None:
        self.primary = primary
        self.fallback = fallback
        self.name = primary.name
        self.dim = primary.dim

    def embed(self, text: str) -> list[float]:
        return self.embed_many([text])[0]

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        try:
            return self.primary.embed_many(texts)
        except Exception:
            self.name = self.fallback.name
            self.dim = self.fallback.dim
            return self.fallback.embed_many(texts)
