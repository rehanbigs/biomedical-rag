"""Stage 3: a FAISS index over all 40,181 passages, built once and saved to disk.

Run:
    python src/index.py --build    # one-off: ~10-20 min on a laptop CPU
    python src/index.py            # load the saved index and run a demo query

Key ideas
---------
* Embedding 40k passages is the expensive step, so we do it ONCE and persist
  three files under data/ (gitignored, because they're rebuilt rather than
  versioned):
      passages.npy   the (40181, 384) float32 embedding matrix, ~62 MB
      bioasq.faiss   the FAISS index built from it
      ids.npy        row number -> passage id (FAISS only knows row numbers)
  This is the most important cache in the project: every later stage and the
  API reuse it.

* IndexFlatIP = "flat" (stores every vector as-is) + "IP" (inner product).
  .search() compares the query against ALL 40k vectors: an exact
  brute-force scan, the same maths as Stage 2's P @ q, just in optimised C++
  with SIMD. At 40k x 384 that's ~15M multiply-adds per query, about 5 ms.

* What breaks at 10 million passages: 10M x 384 x 4 bytes = ~15 GB of RAM,
  and every query scans everything. Approximate indexes trade a little recall
  for speed and memory:
      IVF  - cluster vectors, search only the nearest few clusters
      HNSW - a navigable graph; hop toward the query instead of scanning
      PQ   - compress vectors (e.g. 384 floats -> 48 bytes)
  At 40k vectors exact search is fast enough, and exact means no
  approximation error to explain away in the evaluation.
"""
import argparse
import time

import faiss
import numpy as np

from config import INDEX_PATH, IDS_PATH, EMBEDDINGS_PATH


def build_index():
    from data import passages_and_ids
    from embed import Embedder

    passages, ids = passages_and_ids()
    emb = Embedder()
    print(f"Embedding {len(passages):,} passages (one-off)...")
    t0 = time.time()
    P = emb.encode(passages, batch_size=64, show_progress=True)
    print(f"done in {(time.time() - t0) / 60:.1f} min, matrix {P.shape}")

    index = faiss.IndexFlatIP(P.shape[1])
    index.add(P)                                    # P is already float32 and unit-length

    np.save(EMBEDDINGS_PATH, P)
    faiss.write_index(index, str(INDEX_PATH))
    np.save(IDS_PATH, np.array(ids, dtype=np.int64))
    print(f"saved {INDEX_PATH.name}, {IDS_PATH.name}, {EMBEDDINGS_PATH.name} to {INDEX_PATH.parent}")


class DenseRetriever:
    """Load the saved index once; answer many queries."""

    def __init__(self, embedder=None):
        from embed import Embedder

        if not INDEX_PATH.exists():
            raise FileNotFoundError("No index found. Run: python src/index.py --build")
        self.index = faiss.read_index(str(INDEX_PATH))
        self.ids = np.load(IDS_PATH)
        self.embedder = embedder or Embedder()

    def search(self, query: str, k: int = 5):
        """Returns [(passage_id, cosine_score), ...] best first."""
        q = self.embedder.encode_query(query)
        # FAISS wants a 2-D float32 batch of queries: shape (1, 384), not (384,).
        # A shape or dtype mismatch here is the most common FAISS error.
        scores, rows = self.index.search(q.reshape(1, -1).astype(np.float32), k)
        return [(int(self.ids[r]), float(s)) for r, s in zip(rows[0], scores[0]) if r != -1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true", help="embed all passages and save the index")
    args = parser.parse_args()
    if args.build or not INDEX_PATH.exists():
        build_index()

    from data import id_to_passage
    from embed import cosine_search

    retriever = DenseRetriever()
    print(f"index holds {retriever.index.ntotal:,} vectors of dim {retriever.index.d}")

    # Sanity check: FAISS must agree exactly with the NumPy search from Stage 2.
    question = "What is the function of the BRCA1 gene?"
    P = np.load(EMBEDDINGS_PATH)
    np_rows, _ = cosine_search(retriever.embedder.encode_query(question), P, k=5)
    faiss_hits = retriever.search(question, k=5)
    assert [int(retriever.ids[r]) for r in np_rows] == [pid for pid, _ in faiss_hits], "FAISS != NumPy"
    print("FAISS top-5 matches NumPy top-5 exactly\n")

    t0 = time.perf_counter()
    for _ in range(20):
        retriever.index.search(retriever.embedder.encode_query(question).reshape(1, -1), 50)
    print(f"search latency (top-50, cached query vector): {(time.perf_counter() - t0) / 20 * 1000:.1f} ms\n")

    lookup = id_to_passage()
    print("Q:", question)
    for pid, score in faiss_hits:
        print(f"   {score:.3f}  [{pid}]  {lookup[pid][:110].strip()!r}")


if __name__ == "__main__":
    main()
