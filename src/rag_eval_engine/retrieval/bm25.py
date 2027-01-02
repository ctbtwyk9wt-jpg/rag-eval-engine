"""Okapi BM25 implementation used by the hybrid retriever."""

from __future__ import annotations

import math
from collections import Counter

from rag_eval_engine.textutil import question_terms, terms


class BM25Okapi:
    def __init__(
        self,
        corpus: list[str],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.k1 = k1
        self.b = b
        self.corpus_tokens = [terms(document) for document in corpus]
        self.corpus_size = len(self.corpus_tokens)
        self.doc_len = [len(tokens) for tokens in self.corpus_tokens]
        self.avgdl = (sum(self.doc_len) / self.corpus_size) if self.corpus_size else 0.0
        self.doc_freqs: list[Counter[str]] = []
        document_frequency: Counter[str] = Counter()
        for tokens in self.corpus_tokens:
            frequencies = Counter(tokens)
            self.doc_freqs.append(frequencies)
            document_frequency.update(frequencies.keys())
        self.idf: dict[str, float] = {}
        for term, freq in document_frequency.items():
            self.idf[term] = math.log(1.0 + (self.corpus_size - freq + 0.5) / (freq + 0.5))

    def scores(self, query: str) -> list[float]:
        query_tokens = question_terms(query)
        scores = [0.0] * self.corpus_size
        if not query_tokens or self.corpus_size == 0 or self.avgdl == 0:
            return scores
        for index, frequencies in enumerate(self.doc_freqs):
            score = 0.0
            doc_len = self.doc_len[index]
            for term in query_tokens:
                if term not in frequencies:
                    continue
                tf = frequencies[term]
                idf = self.idf.get(term, 0.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * doc_len / self.avgdl)
                score += idf * (tf * (self.k1 + 1.0)) / denom
            scores[index] = score
        return scores

    def rarity(self, query: str) -> dict[str, float]:
        """The weight of each word of the question. One that no document has is the rarest."""
        unseen = math.log(1.0 + (self.corpus_size + 0.5) / 0.5)
        return {term: self.idf.get(term, unseen) for term in question_terms(query)}

    def ranked_indices(self, query: str) -> list[int]:
        scored = list(enumerate(self.scores(query)))
        scored.sort(key=lambda item: (-item[1], item[0]))
        return [index for index, _ in scored]
