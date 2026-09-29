import numpy as np

from bm25 import BM25, tokenize
from embed import cosine_search
from hybrid import reciprocal_rank_fusion


def test_tokenizer_keeps_biomedical_identifiers():
    assert tokenize("The BRCA1 and IL-6 genes; COVID-19!") == ["brca1", "il-6", "genes", "covid-19"]


def test_rare_terms_get_higher_idf():
    bm = BM25(["cancer gene brca1", "cancer study", "cancer trial"], [10, 20, 30])
    assert bm.idf["brca1"] > bm.idf["cancer"] > 0


def test_bm25_ranks_exact_term_match_first():
    docs = ["capmatinib in glioblastoma", "glioblastoma survival outcomes", "lung cancer screening"]
    bm = BM25(docs, [1, 2, 3])
    assert bm.search("capmatinib glioblastoma", k=3)[0][0] == 1
    assert bm.search("unrelated words", k=3) == []          # zero-score docs are dropped


def test_length_normalisation_favours_short_doc_with_same_tf():
    bm = BM25(["brca1 mutation", "brca1 " + "filler " * 50], [1, 2])
    assert bm.search("brca1", k=2)[0][0] == 1


def test_rrf_rewards_agreement():
    fused = reciprocal_rank_fusion([[1, 2, 3], [2, 1, 4]], k=60)
    ids = [pid for pid, _ in fused]
    assert set(ids[:2]) == {1, 2}           # both lists agree on 1 and 2
    assert dict(fused)[2] == 1 / 62 + 1 / 61


def test_rrf_ignores_raw_score_scale():
    # Only ranks enter RRF, so a passage first in either list scores the same.
    a = dict(reciprocal_rank_fusion([[7], []]))
    b = dict(reciprocal_rank_fusion([[], [7]]))
    assert a[7] == b[7]


def test_cosine_search_orders_best_first():
    m = np.array([[1, 0], [0, 1], [0.6, 0.8]], dtype=np.float32)
    rows, scores = cosine_search(np.array([1, 0], dtype=np.float32), m, k=2)
    assert list(rows) == [0, 2] and scores[0] >= scores[1]
