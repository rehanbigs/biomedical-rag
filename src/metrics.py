"""Retrieval metrics (Stage 6). Pure functions, so they're easy to unit-test.

All take `retrieved` (passage ids, best first) and `relevant` (the set of
gold ids for that question).

Recall@k  = |relevant in top k| / |relevant|
    "What fraction of the evidence did we find?" Ignores order inside the
    top k. With a median of 6 relevant passages, Recall@5 can't reach 1.0
    for most questions; recall_ceiling() reports the best achievable value.

MRR (Mean Reciprocal Rank) = mean over questions of 1 / rank of the FIRST relevant hit
    "How soon does the first useful passage appear?" Rank 1 gives 1.0,
    rank 2 gives 0.5, nothing gives 0. It ignores everything after the
    first hit.

    Recall punishes MISSING evidence and forgives bad ordering.
    MRR punishes a LATE first hit and forgives missing the rest.

nDCG@k = DCG / ideal DCG, where DCG = sum over relevant hits of 1 / log2(rank + 1)
    Rewards finding many relevant passages AND ranking them high. Normalised
    to [0, 1] against the best possible ordering.

Hit@k = 1 if any relevant passage is in the top k.
    For RAG this is the floor: if Hit@5 = 0, the LLM never saw any evidence.
"""
import math


def recall_at_k(retrieved, relevant, k):
    if not relevant:
        return 0.0
    return len(set(retrieved[:k]) & set(relevant)) / len(relevant)


def hit_at_k(retrieved, relevant, k):
    return 1.0 if set(retrieved[:k]) & set(relevant) else 0.0


def reciprocal_rank(retrieved, relevant, k=None):
    for rank, pid in enumerate(retrieved[:k] if k else retrieved, start=1):
        if pid in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved, relevant, k):
    dcg = sum(1.0 / math.log2(rank + 1) for rank, pid in enumerate(retrieved[:k], 1) if pid in relevant)
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0


def recall_ceiling(relevant, k):
    """Best Recall@k any retriever could get: you can't fit 8 relevant passages in 5 slots."""
    return min(len(relevant), k) / len(relevant) if relevant else 0.0
