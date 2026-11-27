"""Dense (FAISS) and sparse (BM25) indexes plus reciprocal rank fusion."""
from __future__ import annotations

import math
from collections import Counter

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from .text import analyze, split_sentences


class DenseIndex:
    def __init__(self, vectors: np.ndarray) -> None:
        self.index = faiss.IndexFlatIP(vectors.shape[1])  # cosine: vectors are L2-normalised
        self.index.add(np.ascontiguousarray(vectors, dtype="float32"))

    def search(self, qvec: np.ndarray, k: int) -> list[tuple[int, float]]:
        k = min(k, self.index.ntotal)
        scores, ids = self.index.search(np.ascontiguousarray(qvec, dtype="float32"), k)
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]


class SparseIndex:
    def __init__(self, docs_tokens: list[list[str]]) -> None:
        self.bm25 = BM25Okapi(docs_tokens)

    def search(self, query_tokens: list[str], k: int) -> list[tuple[int, float]]:
        if not query_tokens:
            return []
        scores = self.bm25.get_scores(query_tokens)
        order = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0]


def rrf(rank_lists: list[list[str]], weights: list[float] | None = None, k: int = 60) -> list[tuple[str, float]]:
    """Reciprocal rank fusion (Cormack et al., 2009): score(d) = sum_i w_i / (k + rank_i(d))."""
    scores: dict[str, float] = {}
    for i, lst in enumerate(rank_lists):
        w = weights[i] if weights else 1.0
        for rank, key in enumerate(lst, start=1):
            scores[key] = scores.get(key, 0.0) + w / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


class TermStats:
    """Corpus-level IDF over sentences; unseen terms get the maximum IDF (they are the
    most informative evidence that a question falls outside the corpus)."""

    def __init__(self, sentences: list[str]) -> None:
        df: Counter[str] = Counter()
        for s in sentences:
            df.update(set(analyze(s)))
        self.n = len(sentences)
        self._df = df
        self.max_idf = math.log((self.n + 1) / 0.5) + 1.0

    def idf(self, term: str) -> float:
        d = self._df.get(term, 0)
        return self.max_idf if d == 0 else math.log((self.n + 1) / (d + 0.5)) + 1.0

    def seen(self, term: str) -> bool:
        return self._df.get(term, 0) > 0
