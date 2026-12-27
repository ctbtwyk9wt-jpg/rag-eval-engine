from rag_eval_engine.retrieval.bm25 import BM25Okapi


def test_bm25_ranks_lexical_match_first() -> None:
    corpus = [
        "Helios API keys must be rotated every 90 days.",
        "The canary deploy receives 10 percent of traffic.",
        "Query logs are retained for 30 days by default.",
    ]
    model = BM25Okapi(corpus)
    scores = model.scores("How often are API keys rotated?")
    assert scores[0] > scores[1]
    assert scores[0] > scores[2]
    assert model.ranked_indices("canary traffic")[0] == 1


def test_bm25_empty_query_returns_zeros() -> None:
    model = BM25Okapi(["alpha", "beta"])
    assert model.scores("") == [0.0, 0.0]
