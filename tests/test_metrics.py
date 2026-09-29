import math

from metrics import recall_at_k, hit_at_k, reciprocal_rank, ndcg_at_k, recall_ceiling


def test_recall_counts_fraction_of_relevant_found():
    assert recall_at_k([1, 2, 3, 4, 5], {2, 9}, 5) == 0.5
    assert recall_at_k([1, 2, 3], {7}, 3) == 0.0


def test_recall_respects_k():
    assert recall_at_k([1, 2, 3, 4], {4}, 3) == 0.0
    assert recall_at_k([1, 2, 3, 4], {4}, 4) == 1.0


def test_mrr_uses_first_relevant_rank_only():
    assert reciprocal_rank([5, 3, 1], {3, 1}) == 0.5
    assert reciprocal_rank([5, 6], {1}) == 0.0
    assert reciprocal_rank([5, 6, 1], {1}, k=2) == 0.0


def test_ndcg_perfect_and_partial():
    assert ndcg_at_k([1, 2], {1, 2}, 2) == 1.0
    # one relevant item at rank 2 out of 1 relevant: (1/log2(3)) / (1/log2(2))
    assert math.isclose(ndcg_at_k([9, 1], {1}, 2), 1 / math.log2(3))


def test_hit_and_ceiling():
    assert hit_at_k([1, 2], {2}, 2) == 1.0
    assert recall_ceiling({1, 2, 3, 4, 5, 6, 7, 8}, 5) == 5 / 8
