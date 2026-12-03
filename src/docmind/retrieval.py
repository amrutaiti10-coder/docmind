"""Three retrievers and a fusion strategy.

* BM25Retriever    - lexical, from scratch (great for exact terms, names, numbers)
* DenseRetriever   - semantic; LSA (TF-IDF + SVD) by default, sentence-transformers if installed
* hybrid_search    - Reciprocal Rank Fusion of the two (robust to different score scales)
"""
from __future__ import annotations

import math
from collections import Counter

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from .text import tokenize


class BM25Retriever:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b

    def fit(self, texts: list[str]) -> "BM25Retriever":
        self.docs = [Counter(tokenize(t)) for t in texts]
        self.lengths = np.array([sum(d.values()) for d in self.docs], dtype=float)
        self.avg_len = float(self.lengths.mean()) if len(texts) else 0.0
        df: Counter = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(texts)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        return self

    def scores(self, query: str) -> np.ndarray:
        q = tokenize(query)
        out = np.zeros(len(self.docs))
        for i, (doc, length) in enumerate(zip(self.docs, self.lengths)):
            norm = self.k1 * (1 - self.b + self.b * length / (self.avg_len or 1))
            for term in q:
                tf = doc.get(term, 0)
                if tf:
                    out[i] += self.idf.get(term, 0.0) * tf * (self.k1 + 1) / (tf + norm)
        return out


class DenseRetriever:
    def __init__(self, backend: str = "lsa", n_components: int = 128, model_name: str = "all-MiniLM-L6-v2"):
        self.backend, self.n_components, self.model_name = backend, n_components, model_name

    def fit(self, texts: list[str]) -> "DenseRetriever":
        if self.backend == "sbert":
            from sentence_transformers import SentenceTransformer  # optional

            self.model = SentenceTransformer(self.model_name)
            self.matrix = self.model.encode(texts, normalize_embeddings=True)
        else:
            self.tfidf = TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None, sublinear_tf=True,
                                         ngram_range=(1, 2))
            X = self.tfidf.fit_transform(texts)
            k = max(2, min(self.n_components, X.shape[0] - 1, X.shape[1] - 1))
            self.svd = TruncatedSVD(k, random_state=0)
            self.matrix = self.svd.fit_transform(X)
            self.matrix /= np.linalg.norm(self.matrix, axis=1, keepdims=True) + 1e-12
        return self

    def scores(self, query: str) -> np.ndarray:
        if self.backend == "sbert":
            q = self.model.encode([query], normalize_embeddings=True)[0]
        else:
            q = self.svd.transform(self.tfidf.transform([query]))[0]
            q = q / (np.linalg.norm(q) + 1e-12)
        return self.matrix @ q


def reciprocal_rank_fusion(rankings: list[np.ndarray], k: int = 60, weights: list[float] | None = None) -> np.ndarray:
    """score(d) = sum_r  w_r / (k + rank_r(d)).  Rank-based, so no score normalisation is needed."""
    weights = weights or [1.0] * len(rankings)
    fused = np.zeros(len(rankings[0]))
    for w, scores in zip(weights, rankings):
        order = np.argsort(-scores, kind="stable")
        ranks = np.empty(len(scores), dtype=int)
        ranks[order] = np.arange(1, len(scores) + 1)
        fused += w / (k + ranks)
    return fused
