from rag_fusion.rrf import reciprocal_rank_fusion


def test_rrf_ordering():
    ranked = {
        "q1": ["a", "b", "c"],
        "q2": ["b", "a", "c"],
    }
    fused = reciprocal_rank_fusion(ranked, k=60)
    ordered = list(fused.keys())
    assert ordered[0] in {"a", "b"}
    assert ordered[1] in {"a", "b"}
    assert ordered[2] == "c"
