"""Deterministic hashing TF embedder for zero-key demos and CI."""

from __future__ import annotations

import hashlib
import math
from collections import Counter

import numpy as np

from rag_eval_engine.textutil import tokenize


class HashingEmbedder:
    """Feature-hashing dense embedder with signed buckets and L2 normalization.

    Word unigrams, bigrams, and character 3-grams are hashed into a fixed
    dimensional space so retrieval stays deterministic without API keys.
    """

    name = "hash"
    # It sees spelling, not meaning. That helps with typos and hurts everywhere else, so BM25 leads.
    rank_weight = 0.1

    def __init__(self, dim: int = 384) -> None:
        if dim < 32:
            raise ValueError("embedding dim must be >= 32")
        self.dim = dim

    def embed(self, text: str) -> list[float]:
        vector = np.zeros(self.dim, dtype=np.float64)
        features = self._features(text)
        if not features:
            return vector.tolist()
        counts = Counter(features)
        for feature, count in counts.items():
            index, sign = self._bucket(feature)
            weight = 1.0 + math.log(count)
            vector[index] += sign * weight
        norm = float(np.linalg.norm(vector))
        if norm > 0:
            vector /= norm
        return vector.astype(np.float64).tolist()

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        return [self.embed(text) for text in texts]

    def _features(self, text: str) -> list[str]:
        tokens = tokenize(text)
        features = list(tokens)
        features.extend(f"{left}_{right}" for left, right in zip(tokens, tokens[1:], strict=False))
        compact = "".join(tokens)
        features.extend(compact[i : i + 3] for i in range(max(0, len(compact) - 2)))
        return features

    def _bucket(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        index = int.from_bytes(digest[:4], "little") % self.dim
        sign = 1.0 if digest[4] & 1 else -1.0
        return index, sign
