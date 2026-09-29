"""Stage 6: evaluate retrieval on all 707 questions. No LLM calls, so it costs nothing.

Run:  python src/eval_retrieval.py
Writes results/retrieval_summary.csv and results/retrieval_per_question.csv.

Why evaluate retrieval SEPARATELY from generation?
    If the right passage never reaches the prompt, no LLM can answer from it.
    Measuring retrieval alone tells you which half of the system to fix: a bad
    answer with good retrieval is a prompt/LLM problem, and a bad answer with
    bad retrieval is a search problem. It's also cheap and deterministic:
    707 questions in about a minute, no API calls, so every retrieval change
    can be measured on the full set.

What it reports
    * Recall@5/10, MRR@10, nDCG@10, Hit@5 for BM25, dense and hybrid (RRF)
    * an RRF k sweep (10, 30, 60, 100): an ablation, not a guess
    * the Recall@5 CEILING: with ~9 relevant passages per question and only 5
      slots, perfect retrieval still can't reach 1.0
    * calibration of the off-topic relevance gate: the top-1 dense score for
      real questions vs off-topic ones, so MIN_DENSE_SCORE is chosen from data
"""
import csv
import time

import numpy as np

from config import CANDIDATES_K, MIN_DENSE_SCORE, RESULTS_DIR
from metrics import recall_at_k, hit_at_k, reciprocal_rank, ndcg_at_k, recall_ceiling

OFF_TOPIC = [
    "What is the best pizza place in Lahore?",
    "Who won the 2022 FIFA World Cup?",
    "How do I reverse a linked list in Python?",
    "What's the weather like tomorrow?",
    "Recommend a good movie for tonight.",
    "How much does a Tesla Model 3 cost?",
    "Write a poem about the ocean.",
    "What is the capital of Australia?",
]


def evaluate(rankings: dict[int, list[int]], gold: dict[int, set[int]]) -> dict:
    """rankings: question id -> retrieved passage ids (best first)."""
    rows = []
    for qid, retrieved in rankings.items():
        rel = gold[qid]
        rows.append({
            "recall@5": recall_at_k(retrieved, rel, 5),
            "recall@10": recall_at_k(retrieved, rel, 10),
            "mrr@10": reciprocal_rank(retrieved, rel, 10),
            "ndcg@10": ndcg_at_k(retrieved, rel, 10),
            "hit@5": hit_at_k(retrieved, rel, 5),
        })
    return {m: float(np.mean([r[m] for r in rows])) for m in rows[0]}, rows


def main():
    from bm25 import build_bm25
    from data import load_qa
    from hybrid import reciprocal_rank_fusion
    from index import DenseRetriever

    qa = load_qa()
    qids, questions = qa["id"], qa["question"]
    gold = {qid: set(ids) for qid, ids in zip(qids, qa["relevant_passage_ids"])}

    dense = DenseRetriever()
    bm25 = build_bm25()

    # Dense: encode all 707 questions in ONE batched call, then one batched
    # FAISS search. Far faster than 707 separate calls.
    t0 = time.time()
    Q = dense.embedder.encode(questions, batch_size=64)
    scores, rows = dense.index.search(Q, CANDIDATES_K)
    dense_rank = {qid: [int(dense.ids[r]) for r in rr] for qid, rr in zip(qids, rows)}
    top1 = scores[:, 0]
    print(f"dense retrieval for {len(qids)} questions: {time.time() - t0:.1f}s")

    t0 = time.time()
    bm25_rank = {qid: [pid for pid, _ in bm25.search(q, k=CANDIDATES_K)] for qid, q in zip(qids, questions)}
    print(f"bm25 retrieval for {len(qids)} questions: {time.time() - t0:.1f}s\n")

    def hybrid(k_rrf, w_dense=1.0, w_bm25=1.0):
        return {qid: [p for p, _ in reciprocal_rank_fusion([dense_rank[qid], bm25_rank[qid]], k=k_rrf,
                                                           weights=[w_dense, w_bm25])]
                for qid in qids}

    systems = {"BM25": bm25_rank, "Dense (all-MiniLM-L6-v2)": dense_rank, "Hybrid (RRF k=60)": hybrid(60)}
    # Ablations: the RRF constant, and weighting BM25 above dense (it wins head-to-head here).
    sweep = {f"Hybrid (RRF k={k})": hybrid(k) for k in (10, 30, 100)}
    sweep.update({f"Hybrid (k=60, bm25 x{w})": hybrid(60, 1.0, w) for w in (1.5, 2.0, 3.0)})

    summary, per_q = [], {}
    for name, ranking in {**systems, **sweep}.items():
        means, rows_ = evaluate(ranking, gold)
        summary.append({"method": name, **{m: round(v, 4) for m, v in means.items()}})
        per_q[name] = rows_

    ceiling5 = np.mean([recall_ceiling(gold[q], 5) for q in qids])
    ceiling10 = np.mean([recall_ceiling(gold[q], 10) for q in qids])

    print(f"{'method':<30} {'R@5':>6} {'R@10':>6} {'MRR@10':>7} {'nDCG@10':>8} {'Hit@5':>6}")
    for s in summary:
        print(f"{s['method']:<30} {s['recall@5']:>6.3f} {s['recall@10']:>6.3f} {s['mrr@10']:>7.3f} "
              f"{s['ndcg@10']:>8.3f} {s['hit@5']:>6.3f}")
    print(f"{'(perfect retriever ceiling)':<30} {ceiling5:>6.3f} {ceiling10:>6.3f}")

    with open(RESULTS_DIR / "retrieval_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
        w.writerow({"method": "ceiling (perfect retriever)", "recall@5": round(ceiling5, 4),
                    "recall@10": round(ceiling10, 4)})

    # Per-question file: lets you find WHERE each method fails, not just the averages.
    hyb = per_q["Hybrid (RRF k=60)"]
    with open(RESULTS_DIR / "retrieval_per_question.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["qid", "question", "n_relevant", "bm25_r@5", "dense_r@5", "hybrid_r@5", "hybrid_mrr@10",
                    "dense_top1_score"])
        for i, qid in enumerate(qids):
            w.writerow([qid, questions[i], len(gold[qid]), round(per_q["BM25"][i]["recall@5"], 3),
                        round(per_q["Dense (all-MiniLM-L6-v2)"][i]["recall@5"], 3),
                        round(hyb[i]["recall@5"], 3), round(hyb[i]["mrr@10"], 3), round(float(top1[i]), 3)])

    # Who wins head-to-head, question by question?
    b = np.array([r["recall@5"] for r in per_q["BM25"]])
    d = np.array([r["recall@5"] for r in per_q["Dense (all-MiniLM-L6-v2)"]])
    print(f"\nper question, Recall@5: BM25 better on {int((b > d).sum())}, dense better on {int((d > b).sum())}, "
          f"tied on {int((b == d).sum())}")
    misses = sum(1 for r in hyb if r["hit@5"] == 0)
    print(f"hybrid finds NO relevant passage in the top 5 for {misses} of {len(qids)} questions "
          f"({misses / len(qids):.1%}): the LLM gets no evidence for these")

    # Relevance-gate calibration
    off = dense.embedder.encode(OFF_TOPIC)
    off_top1, _ = dense.index.search(off, 1)
    print("\nrelevance gate calibration (top-1 dense cosine):")
    print(f"  real questions: min {top1.min():.2f}, 1st pct {np.percentile(top1, 1):.2f}, "
          f"median {np.median(top1):.2f}")
    print(f"  off-topic:      max {off_top1.max():.2f}, median {np.median(off_top1):.2f}")
    for t in (0.26, 0.28, 0.30, 0.32):
        mark = "  <- MIN_DENSE_SCORE" if abs(t - MIN_DENSE_SCORE) < 1e-9 else ""
        print(f"  threshold {t:.2f}: wrongly refuses {int((top1 < t).sum()):>3} real questions, "
              f"blocks {int((off_top1[:, 0] < t).sum())}/{len(OFF_TOPIC)} off-topic{mark}")
    print(f"\nwrote {RESULTS_DIR / 'retrieval_summary.csv'} and retrieval_per_question.csv")


if __name__ == "__main__":
    main()
