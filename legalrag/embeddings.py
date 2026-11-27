"""Dense embedding backends.

LSAEmbedder           offline, dependency-light (TF-IDF -> truncated SVD). Used in the
                      sandbox/CI where model weights cannot be downloaded.
SentenceTransformerEmbedder
                      real neural embeddings (e.g. BAAI/bge-small-en-v1.5,
                      sentence-transformers/all-MiniLM-L6-v2). Use this for the
                      production/ablation runs on a machine with model access.
"""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from .text import analyze


def _l2(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return (x / n).astype("float32")


class LSAEmbedder:
    def __init__(self, dim: int = 128, ngram: tuple[int, int] = (1, 2)) -> None:
        self.dim = dim
        self.name = f"lsa-{dim}"
        self._tfidf = TfidfVectorizer(analyzer=lambda t: _ngrams(analyze(t), ngram), sublinear_tf=True)
        self._svd: TruncatedSVD | None = None

    def fit(self, texts: list[str]) -> "LSAEmbedder":
        x = self._tfidf.fit_transform(texts)
        k = max(2, min(self.dim, x.shape[1] - 1, x.shape[0] - 1))
        self._svd = TruncatedSVD(n_components=k, random_state=0).fit(x)
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        assert self._svd is not None, "call fit() first"
        return _l2(self._svd.transform(self._tfidf.transform(texts)))


def _ngrams(tokens: list[str], ngram: tuple[int, int]) -> list[str]:
    out = list(tokens)
    if ngram[1] >= 2:
        out += [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]
    return out


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        from sentence_transformers import SentenceTransformer  # optional dependency

        self.name = model_name
        self._model = SentenceTransformer(model_name)
        self.dim = self._model.get_sentence_embedding_dimension()

    def fit(self, texts: list[str]) -> "SentenceTransformerEmbedder":
        return self  # pretrained

    def encode(self, texts: list[str]) -> np.ndarray:
        return _l2(np.asarray(self._model.encode(texts, normalize_embeddings=True)))


def make_embedder(spec: str = "lsa-128"):
    """'lsa-128' -> LSAEmbedder(128);  'st:BAAI/bge-small-en-v1.5' -> SentenceTransformerEmbedder."""
    if spec.startswith("st:"):
        return SentenceTransformerEmbedder(spec[3:])
    if spec.startswith("lsa-"):
        return LSAEmbedder(int(spec.split("-", 1)[1]))
    raise ValueError(f"unknown embedder spec {spec!r}")
