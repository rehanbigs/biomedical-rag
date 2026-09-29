"""Stage 4a: BM25 keyword search, implemented from scratch with an inverted index.

Run:  python src/bm25.py "BRCA1 function"

Why keyword search at all, when we have embeddings?
    Dense vectors capture meaning but blur exact tokens. Biomedical questions
    are full of exact tokens that matter: gene names (BRCA1 vs BRCA2), drug
    codes (capmatinib), mutations (V600E). BM25 matches those literally.

The BM25 score of document D for query Q is a sum over query terms t:

    score(D, Q) = sum_t  IDF(t) * tf(t,D) * (k1 + 1)
                                 -------------------------------------------
                                 tf(t,D) + k1 * (1 - b + b * |D| / avgdl)

  tf(t,D)  how many times t occurs in D
  IDF(t)   inverse document frequency: rare terms count more.
           IDF = ln(1 + (N - df + 0.5) / (df + 0.5)), where df = docs containing t.
           Without IDF, "the" or "patients" would dominate every score.
           "capmatinib" appears in a handful of docs, so a match on it is
           strong evidence.
  k1       term-frequency SATURATION (1.2-2.0). The 1st occurrence of a word
           matters a lot, the 10th barely at all. k1 controls how fast tf
           stops paying off; k1=0 ignores tf entirely.
  b        LENGTH NORMALISATION (0-1). A long document mentions everything a
           bit; b=0.75 discounts matches in long documents relative to the
           average length avgdl. b=0 turns normalisation off.

Implementation: an INVERTED INDEX maps term -> (doc rows containing it, tf in
each). A query only touches the posting lists of its own terms, not all 40k
documents. That's how Elasticsearch/Lucene do it, minus compression.
"""
import re
import sys
from collections import Counter, defaultdict

import numpy as np

from config import BM25_K1, BM25_B

# A small stopword list. These words carry no topical signal, and removing them
# shrinks the index. We deliberately do NOT stem ("mutations" -> "mutat"):
# stemmers are tuned for everyday English and can mangle biomedical tokens.
STOPWORDS = frozenset("""
a an and are as at be been but by can did do does for from had has have how in into is it its
of on or that the their them then there these they this to was were what when where which who
why will with would we our you your not no than such may also between both each other all any
""".split())

# Keep hyphenated and alphanumeric tokens whole: "il-6", "covid-19", "brca1", "v600e".
TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


class BM25:
    def __init__(self, documents: list[str], ids: list[int], k1: float = BM25_K1, b: float = BM25_B):
        self.ids = np.asarray(ids)
        self.k1, self.b = k1, b
        self.N = len(documents)

        postings = defaultdict(lambda: ([], []))    # term -> ([doc rows], [tf values])
        self.doc_len = np.zeros(self.N, dtype=np.float32)
        for row, doc in enumerate(documents):
            tokens = tokenize(doc)
            self.doc_len[row] = len(tokens)
            for term, tf in Counter(tokens).items():
                postings[term][0].append(row)
                postings[term][1].append(tf)
        self.avgdl = float(self.doc_len.mean())

        # Freeze posting lists into NumPy arrays and precompute IDF per term.
        self.postings = {}
        self.idf = {}
        for term, (rows, tfs) in postings.items():
            self.postings[term] = (np.array(rows, dtype=np.int32), np.array(tfs, dtype=np.float32))
            df = len(rows)
            # The "+1 inside the log" (Lucene's variant) keeps IDF positive even
            # for terms in more than half the documents.
            self.idf[term] = float(np.log(1 + (self.N - df + 0.5) / (df + 0.5)))

        # Per-document length factor, computed once: k1 * (1 - b + b * |D| / avgdl)
        self._len_norm = self.k1 * (1 - self.b + self.b * self.doc_len / self.avgdl)

    def scores(self, query: str) -> np.ndarray:
        """BM25 score for every document (most will be 0)."""
        scores = np.zeros(self.N, dtype=np.float32)
        for term in set(tokenize(query)):            # set(): a repeated query word shouldn't count twice
            if term not in self.postings:
                continue                             # unseen word: contributes nothing
            rows, tf = self.postings[term]
            scores[rows] += self.idf[term] * tf * (self.k1 + 1) / (tf + self._len_norm[rows])
        return scores

    def search(self, query: str, k: int = 5):
        """Returns [(passage_id, bm25_score), ...] best first. Zero-score docs are dropped."""
        s = self.scores(query)
        k = min(k, self.N)
        top = np.argpartition(-s, k - 1)[:k]
        top = top[np.argsort(-s[top])]
        return [(int(self.ids[r]), float(s[r])) for r in top if s[r] > 0]

    def explain(self, query: str, passage_id: int) -> dict:
        """Per-term contribution for one document: useful for debugging rankings."""
        row = int(np.where(self.ids == passage_id)[0][0])
        out = {}
        for term in set(tokenize(query)):
            if term in self.postings:
                rows, tf = self.postings[term]
                hit = np.where(rows == row)[0]
                if len(hit):
                    t = tf[hit[0]]
                    out[term] = round(float(self.idf[term] * t * (self.k1 + 1) / (t + self._len_norm[row])), 3)
        return out


def build_bm25() -> BM25:
    from data import passages_and_ids
    passages, ids = passages_and_ids()
    return BM25(passages, ids)


def main():
    import time
    from data import id_to_passage

    query = " ".join(sys.argv[1:]) or "Is capmatinib effective for glioblastoma?"
    t0 = time.time()
    bm25 = build_bm25()
    print(f"built inverted index: {bm25.N:,} docs, {len(bm25.postings):,} terms, "
          f"avgdl {bm25.avgdl:.0f} tokens, {time.time() - t0:.1f}s")
    print("query tokens:", tokenize(query))
    print("IDF:", {t: round(bm25.idf.get(t, 0), 2) for t in set(tokenize(query))}, "\n")
    lookup = id_to_passage()
    for pid, score in bm25.search(query, k=5):
        print(f"  {score:6.2f}  [{pid}]  {bm25.explain(query, pid)}  {lookup[pid][:80].strip()!r}")


if __name__ == "__main__":
    main()
