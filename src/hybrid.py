"""Stage 4b: hybrid retrieval, fusing BM25 and dense rankings with Reciprocal Rank Fusion.

Run:  python src/hybrid.py "What is the function of BRCA1?"

Why not just add the scores?
    BM25 scores are unbounded (0 to ~40 here) and depend on query length;
    cosine scores live in [-1, 1] and cluster around 0.3-0.7. Adding them lets
    BM25 dominate, and any fixed weight you tune breaks on the next query.
    The scales are incompatible.

Reciprocal Rank Fusion (Cormack et al., 2009) ignores scores and uses only RANKS:

        RRF(d) = sum over retrievers r of   1 / (k + rank_r(d))

    A passage ranked 1st by both: 1/61 + 1/61. Ranked 1st by one and missing
    from the other: 1/61. So agreement between retrievers wins, and no score
    calibration is needed.

    k (default 60) controls how fast the reward decays with rank. Small k gives
    the very top ranks huge weight ("trust each retriever's #1"); large k
    flattens things so that appearing in both lists matters more than
    exact position. The paper found 60 robust; eval_retrieval.py sweeps it.

    Weights: on this corpus BM25 wins head-to-head, so its ranks count 1.5x
    (config.RRF_WEIGHT_BM25). That matches BM25's Recall@5 while keeping the
    hybrid's better Hit@5. It was tuned on the eval set itself, so treat the
    small gain as optimistic.
"""
import sys
from collections import defaultdict

from config import CANDIDATES_K, FINAL_K, RRF_K, RRF_WEIGHT_DENSE, RRF_WEIGHT_BM25


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = RRF_K, weights: list[float] | None = None):
    """rankings: one list of passage ids per retriever, best first.
    Returns [(passage_id, rrf_score), ...] best first."""
    weights = weights or [1.0] * len(rankings)
    fused = defaultdict(float)
    for ranking, w in zip(rankings, weights):
        for rank, pid in enumerate(ranking, start=1):     # ranks start at 1, as in the paper
            fused[pid] += w / (k + rank)
    return sorted(fused.items(), key=lambda kv: kv[1], reverse=True)


class HybridRetriever:
    def __init__(self, dense, bm25, rrf_k: int = RRF_K, candidates: int = CANDIDATES_K,
                 weights: tuple[float, float] = (RRF_WEIGHT_DENSE, RRF_WEIGHT_BM25)):
        self.dense, self.bm25 = dense, bm25
        self.rrf_k, self.candidates, self.weights = rrf_k, candidates, list(weights)

    def search(self, query: str, k: int = FINAL_K, mode: str = "hybrid"):
        """Returns (hits, debug). hits = [(passage_id, score)], debug has per-retriever ranks
        so a caller can see WHY a passage was chosen."""
        dense_hits = self.dense.search(query, k=self.candidates) if mode in ("hybrid", "dense") else []
        bm25_hits = self.bm25.search(query, k=self.candidates) if mode in ("hybrid", "bm25") else []
        debug = {
            "dense_top_score": dense_hits[0][1] if dense_hits else None,
            "dense_rank": {pid: r for r, (pid, _) in enumerate(dense_hits, 1)},
            "bm25_rank": {pid: r for r, (pid, _) in enumerate(bm25_hits, 1)},
        }
        if mode == "dense":
            return dense_hits[:k], debug
        if mode == "bm25":
            return bm25_hits[:k], debug
        fused = reciprocal_rank_fusion([[p for p, _ in dense_hits], [p for p, _ in bm25_hits]],
                                       k=self.rrf_k, weights=self.weights)
        return fused[:k], debug


def main():
    from bm25 import build_bm25
    from data import id_to_passage
    from index import DenseRetriever

    query = " ".join(sys.argv[1:]) or "What is the function of BRCA1?"
    hybrid = HybridRetriever(DenseRetriever(), build_bm25())
    hits, dbg = hybrid.search(query, k=5)
    lookup = id_to_passage()
    print("Q:", query, "\n")
    print(f"{'rrf':>7} {'dense#':>6} {'bm25#':>6}  passage")
    for pid, score in hits:
        print(f"{score:7.4f} {dbg['dense_rank'].get(pid, '-'):>6} {dbg['bm25_rank'].get(pid, '-'):>6}  "
              f"[{pid}] {lookup[pid][:80].strip()!r}")


if __name__ == "__main__":
    main()
