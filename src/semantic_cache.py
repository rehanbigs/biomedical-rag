"""Answer cache for the API: exact match first, then SEMANTIC match.

Two layers:
  1. Exact: normalised question text (lowercase, collapsed whitespace) -> answer.
     Free, and never wrong.
  2. Semantic: "Which bacteria caused plague?" vs "What bacterium causes the
     plague?" (cosine 0.949). Same question in different words, so serve the
     cached answer and skip retrieval + LLM entirely.

THE TRAP, measured on our embedding model (all-MiniLM-L6-v2):
     0.907  "What is the function of BRCA1?"  vs  "... BRCA2?"         DIFFERENT question
     0.906  "Mode of inheritance of nemaline myopathy?" vs "How is it inherited?"  SAME question
  No cosine threshold separates these. A naive semantic cache would serve the
  BRCA1 answer to a BRCA2 question: confidently wrong, and fast.

THE FIX: a semantic hit needs high similarity AND identical KEY TERMS: tokens
  containing a digit (brca1, il-6, v600e) or very rare words (IDF >= 7, mostly
  drug and gene names, from the BM25 index). Paraphrases keep their key terms;
  BRCA1 vs BRCA2 doesn't.

Entries expire after a TTL, because the corpus or prompt may change, and the
cache is namespaced by request parameters (mode, k) so a dense-only answer is
never served for a hybrid request.
"""
from __future__ import annotations

import re
import threading
import time

import numpy as np


def normalise(q: str) -> str:
    return re.sub(r"\s+", " ", q.strip().lower()).rstrip("?.! ")


class SemanticCache:
    def __init__(self, embedder, key_terms_fn=None, threshold: float = 0.92,
                 ttl_s: float = 3600, max_items: int = 2000):
        self.embedder = embedder
        self.key_terms_fn = key_terms_fn or (lambda q: frozenset())
        self.threshold, self.ttl_s, self.max_items = threshold, ttl_s, max_items
        self._exact = {}           # (namespace, normalised q) -> (value, created)
        self._entries = []         # [(namespace, vector, key_terms, value, created)]
        self._lock = threading.Lock()
        self.stats = {"exact_hits": 0, "semantic_hits": 0, "misses": 0}

    def get(self, question: str, namespace: str = ""):
        """Returns (value, how) with how in {"exact", "semantic:0.95"}, or None on a miss."""
        now = time.time()
        key = (namespace, normalise(question))
        with self._lock:
            hit = self._exact.get(key)
            if hit and now - hit[1] < self.ttl_s:
                self.stats["exact_hits"] += 1
                return hit[0], "exact"

        vec = self.embedder.encode_query(question)
        terms = self.key_terms_fn(question)
        with self._lock:
            best, best_sim = None, -1.0
            for ns, v, t, value, created in self._entries:
                if ns != namespace or now - created >= self.ttl_s or t != terms:
                    continue
                sim = float(v @ vec)
                if sim > best_sim:
                    best, best_sim = value, sim
            if best is not None and best_sim >= self.threshold:
                self.stats["semantic_hits"] += 1
                return best, f"semantic:{best_sim:.3f}"
            self.stats["misses"] += 1
            return None

    def put(self, question: str, value, namespace: str = ""):
        vec = self.embedder.encode_query(question)
        terms = self.key_terms_fn(question)
        with self._lock:
            now = time.time()
            self._exact[(namespace, normalise(question))] = (value, now)
            self._entries.append((namespace, vec, terms, value, now))
            if len(self._entries) > self.max_items:           # evict oldest first (FIFO)
                self._entries.pop(0)
            if len(self._exact) > self.max_items:
                self._exact.pop(next(iter(self._exact)))

    def clear(self):
        with self._lock:
            self._exact.clear()
            self._entries.clear()


def make_key_terms_fn(bm25, min_idf: float = 7.0):
    """Key terms = tokens containing a digit, or tokens rare enough to be names."""
    from bm25 import tokenize

    def key_terms(question: str) -> frozenset:
        return frozenset(t for t in tokenize(question)
                         if any(c.isdigit() for c in t) or bm25.idf.get(t, min_idf) >= min_idf)
    return key_terms
