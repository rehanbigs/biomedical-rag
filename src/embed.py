"""Stage 2: turn text into vectors, and search by meaning using only NumPy.

Run:  python src/embed.py
(Embeds the first 2,000 passages, about a minute on CPU, and runs a few queries.)

Key ideas
---------
* An EMBEDDING is a list of numbers (here 384 of them) that places a piece of
  text in space so that texts with similar MEANING land close together.
  all-MiniLM-L6-v2 is a small sentence-transformer (22M parameters): fast on
  CPU, good enough for passage retrieval, and a common baseline.

* COSINE SIMILARITY measures the angle between two vectors:
        cos(a, b) = (a . b) / (|a| * |b|)
  If every vector is first scaled to length 1 ("L2-normalised"), the
  denominator is 1, so cosine similarity IS the plain dot product a . b.
  That is why we pass normalize_embeddings=True: search becomes one
  matrix-vector multiply, P @ q, which NumPy does in milliseconds.

* Weakness: dense vectors capture meaning but blur exact tokens. A query for
  the gene "BRCA1" may also pull in passages about BRCA2 or "breast cancer
  genes" in general. Stage 4 adds keyword search (BM25) to fix that.

* Truncation: MiniLM reads at most 256 word-pieces. A median passage is ~204
  words (about 270 word-pieces), so the tail of long passages is ignored.
  This is a real limitation worth mentioning in interviews; chunking passages
  would be the fix.
"""
from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer

from config import EMBED_MODEL


class Embedder:
    """Wraps the sentence-transformer so the rest of the code never touches it directly."""

    def __init__(self, model_name: str = EMBED_MODEL):
        # Downloads ~90 MB the first time, then loads from the local cache.
        self.model = SentenceTransformer(model_name, device="cpu")
        self.dim = self.model.get_sentence_embedding_dimension()   # 384
        # CACHING: users repeat questions. Wrapping the query encoder in an
        # LRU cache means a repeated question skips the model entirely.
        # (lru_cache needs hashable arguments; a str is hashable.)
        self.encode_query = lru_cache(maxsize=2048)(self._encode_query)

    def encode(self, texts, batch_size: int = 64, show_progress: bool = False) -> np.ndarray:
        """Many texts -> (n, 384) float32 matrix of unit-length rows.

        Batching: the model processes `batch_size` texts in one forward pass,
        which is much faster than encoding one at a time.
        float32: FAISS requires it, and it halves memory versus float64.
        """
        vecs = self.model.encode(
            list(texts),
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
        )
        return vecs.astype(np.float32)

    def _encode_query(self, text: str) -> np.ndarray:
        vec = self.encode([text])[0]
        vec.setflags(write=False)   # cached arrays are shared: make them read-only
        return vec


def cosine_search(query_vec: np.ndarray, matrix: np.ndarray, k: int = 5):
    """Exact nearest-neighbour search in NumPy. Returns (row_indices, scores).

    matrix @ query_vec gives one similarity score per passage. Then:
    np.argpartition finds the top-k in O(n) without sorting all n scores,
    and we sort only those k. That's the same trick FAISS uses internally.
    """
    scores = matrix @ query_vec                       # shape (n,)
    k = min(k, len(scores))
    top = np.argpartition(-scores, k - 1)[:k]         # unordered top-k
    top = top[np.argsort(-scores[top])]               # order them best-first
    return top, scores[top]


def main():
    from data import passages_and_ids

    passages, ids = passages_and_ids()
    n = 2000
    emb = Embedder()
    print(f"Embedding the first {n} passages with {EMBED_MODEL} ({emb.dim} dims)...")
    P = emb.encode(passages[:n], show_progress=True)
    print("matrix shape:", P.shape, P.dtype)
    print("row norms (should all be 1.0):", np.round(np.linalg.norm(P[:3], axis=1), 4))

    # Proof that dot product == cosine similarity on unit vectors:
    a, b = P[0], P[1]
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    print(f"cosine(p0, p1) = {cos:.6f}   dot(p0, p1) = {float(a @ b):.6f}\n")

    # Questions chosen to match passages that exist in the first 2,000 rows.
    for question in [
        "Which virus is associated with subacute thyroiditis?",
        "What are the side effects of statins?",
        "How does insulin regulate blood glucose?",
    ]:
        rows, scores = cosine_search(emb.encode_query(question), P, k=3)
        print("Q:", question)
        for r, s in zip(rows, scores):
            print(f"   {s:.3f}  [{ids[r]}]  {passages[r][:110].strip()!r}")
        print()


if __name__ == "__main__":
    main()
