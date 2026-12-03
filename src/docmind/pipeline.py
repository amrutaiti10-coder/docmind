from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np

from .chunking import Chunk, chunk_corpus
from .generate import Answer, make_answerer
from .loaders import load_directory
from .retrieval import BM25Retriever, DenseRetriever, reciprocal_rank_fusion


class DocMind:
    """Index a folder of documents, then retrieve and answer with citations."""

    def __init__(self, dense_backend: str = "lsa", max_words: int = 120, overlap_words: int = 30):
        self.dense_backend, self.max_words, self.overlap_words = dense_backend, max_words, overlap_words
        self.chunks: list[Chunk] = []

    # -------------------------------------------------------------- indexing
    def index(self, directory: str | Path) -> "DocMind":
        self.chunks = chunk_corpus(load_directory(directory), self.max_words, self.overlap_words)
        texts = [c.text for c in self.chunks]
        self.bm25 = BM25Retriever().fit(texts)
        self.dense = DenseRetriever(self.dense_backend).fit(texts)
        return self

    def save(self, path: str | Path) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | Path) -> "DocMind":
        return joblib.load(path)

    # ------------------------------------------------------------- retrieval
    def search(self, query: str, k: int = 4, method: str = "hybrid") -> list[dict]:
        bm, de = self.bm25.scores(query), self.dense.scores(query)
        if method == "bm25":
            scores = bm
        elif method == "dense":
            scores = de
        else:
            scores = reciprocal_rank_fusion([bm, de])
        top = np.argsort(-scores, kind="stable")[:k]
        return [{"chunk_id": int(i), "source": self.chunks[i].source, "text": self.chunks[i].text,
                 "score": float(scores[i])} for i in top]

    def ask(self, query: str, k: int = 4, method: str = "hybrid", mode: str = "auto") -> Answer:
        return make_answerer(mode).answer(query, self.search(query, k, method))
