"""Score the retrievers on SciFact, a public benchmark whose questions we did not write.

    python evals/scifact.py            # BM25 and the hashing embedder, 20 seconds
    python evals/scifact.py --local    # adds the local models, several minutes

300 scientific claims against 5,183 abstracts, the same split BEIR uses. BEIR (arXiv:2104.08663,
table 2) reports nDCG@10 = 0.665 for BM25, so the first row also checks our BM25 against a published
number. The data (3 MB) is downloaded once; claims are CC BY 4.0, abstracts ODC-By 1.0.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

from rag_eval_engine.embeddings.base import Embedder
from rag_eval_engine.embeddings.hashing import HashingEmbedder
from rag_eval_engine.embeddings.local import MODEL_SHA256, LocalEmbedder
from rag_eval_engine.eval.metrics import bootstrap_ci, ndcg_at_k, recall_at_k
from rag_eval_engine.retrieval.bm25 import BM25Okapi
from rag_eval_engine.retrieval.hybrid import READ_TOP
from rag_eval_engine.retrieval.reader import Reader
from rag_eval_engine.retrieval.rrf import reciprocal_rank_fusion
from rag_eval_engine.settings import Settings

URL = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
SHA256 = "11c621288d41ac144d29b13b0f8503b3820b7d6e8b1f6ff24dff335c196d76be"
CACHE = Path(__file__).parent / ".cache" / "scifact.tar.gz"
REPORT = Path(__file__).parent / "scifact.json"


def load() -> tuple[list[str], list[str], list[tuple[str, list[str]]]]:
    if not CACHE.exists():
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL, timeout=60) as response:
            CACHE.write_bytes(response.read())
    if hashlib.sha256(CACHE.read_bytes()).hexdigest() != SHA256:
        raise SystemExit(f"{CACHE} is not the expected SciFact release; delete it and retry")
    with tarfile.open(CACHE) as archive:
        corpus = [json.loads(line) for line in archive.extractfile("data/corpus.jsonl")]
        claims = [json.loads(line) for line in archive.extractfile("data/claims_dev.jsonl")]
    ids = [str(row["doc_id"]) for row in corpus]
    texts = [f"{row['title']}\n{' '.join(row['abstract'])}" for row in corpus]
    return ids, texts, [(row["claim"], [str(i) for i in row["cited_doc_ids"]]) for row in claims]


def embed_corpus(embedder: Embedder, texts: list[str]) -> np.ndarray:
    if embedder.name != "local":
        return np.array(embedder.embed_many(texts))
    cached = CACHE.parent / f"scifact-{MODEL_SHA256[:12]}.npy"
    if not cached.exists():
        np.save(cached, np.array(embedder.embed_many(texts)))
    return np.load(cached)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", action="store_true", help="also score the local models")
    embedders: list[Embedder] = [HashingEmbedder()]
    local = parser.parse_args().local
    if local:
        embedders.append(LocalEmbedder(Settings().model_cache_dir))

    ids, texts, claims = load()
    bm25 = BM25Okapi(texts)
    lexical = [[ids[i] for i in bm25.ranked_indices(claim)] for claim, _ in claims]
    ranked = {"bm25": [ranking[:100] for ranking in lexical]}
    for embedder in embedders:
        matrix = embed_corpus(embedder, texts)
        weights = [1.0, getattr(embedder, "rank_weight", 1.0)]
        vector, hybrid = [], []
        for (claim, _), words in zip(claims, lexical, strict=True):
            order = np.argsort(-(matrix @ np.array(embedder.embed(claim))), kind="stable")
            meaning = [ids[i] for i in order]
            fused = reciprocal_rank_fusion([words, meaning], weights=weights)
            vector.append(meaning[:100])
            hybrid.append(sorted(fused, key=lambda i: (-fused[i], i))[:100])
        ranked |= {f"vector_{embedder.name}": vector, f"hybrid_{embedder.name}": hybrid}

    if local:
        reader, text_of = Reader(Settings().model_cache_dir), dict(zip(ids, texts, strict=True))
        ranked["hybrid_local_reader"] = []
        for (claim, _), top in zip(claims, ranked["hybrid_local"], strict=True):
            order = np.argsort(-reader.score(claim, [text_of[i] for i in top[:READ_TOP]]))
            ranked["hybrid_local_reader"].append([top[i] for i in order] + top[READ_TOP:])

    report = {"queries": len(claims), "documents": len(ids), "published_bm25_ndcg_at_10": 0.665}
    print("| Retriever | nDCG@10 | 95% CI | Recall@10 | Recall@100 |")
    print("| --- | ---: | --- | ---: | ---: |")
    for name, lists in ranked.items():
        pairs = list(zip(lists, (relevant for _, relevant in claims), strict=True))
        ndcg = [ndcg_at_k(top, relevant, 10) for top, relevant in pairs]
        report[name] = {
            "ndcg_at_10": round(float(np.mean(ndcg)), 4),
            "ndcg_ci95": bootstrap_ci(ndcg),
            "recall_at_10": round(float(np.mean([recall_at_k(t, r, 10) for t, r in pairs])), 4),
            "recall_at_100": round(float(np.mean([recall_at_k(t, r, 100) for t, r in pairs])), 4),
        }
        row = report[name]
        low, high = row["ndcg_ci95"]
        print(
            f"| {name} | {row['ndcg_at_10']:.3f} | {low:.3f}–{high:.3f} "
            f"| {row['recall_at_10']:.3f} | {row['recall_at_100']:.3f} |"
        )
    REPORT.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
