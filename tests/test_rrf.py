from rag_eval_engine.retrieval.rrf import reciprocal_rank_fusion


def test_rrf_prefers_items_ranked_high_in_both_lists() -> None:
    fused = reciprocal_rank_fusion(
        [
            ["a", "b", "c"],
            ["b", "a", "d"],
        ],
        k=60,
    )
    assert fused["a"] > fused["c"]
    assert fused["b"] > fused["d"]
    # a and b each appear first in one list and second in the other
    assert abs(fused["a"] - fused["b"]) < 1e-12


def test_rrf_formula_matches_manual_score() -> None:
    fused = reciprocal_rank_fusion([["x", "y"]], k=60)
    assert fused["x"] == 1 / 61
    assert fused["y"] == 1 / 62


def test_weight_decides_how_much_a_ranking_counts() -> None:
    rankings = [["a", "b"], ["b", "a"]]
    assert reciprocal_rank_fusion(rankings, weights=[1.0, 0.1])["a"] > 1 / 61
    even = reciprocal_rank_fusion(rankings)
    assert even["a"] == even["b"]
    led = reciprocal_rank_fusion(rankings, weights=[1.0, 0.1])
    assert led["a"] > led["b"]
