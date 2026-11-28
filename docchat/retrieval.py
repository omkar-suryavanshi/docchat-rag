"""Hybrid retrieval: BM25 (keywords) + dense embeddings (meaning), merged with
Reciprocal Rank Fusion (RRF)."""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

TOKEN = re.compile(r"[a-z0-9]+")
STOP = set("a an the of to in on for and or is are was were be by with as at from that this it its "
           "what which who whom when where why how did do does".split())


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP]


class BM25:
    """Classic Okapi BM25, implemented from scratch (no extra dependency)."""

    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tfs = [Counter(tokenize(d)) for d in docs]
        self.lens = np.array([sum(tf.values()) for tf in self.tfs], dtype=float)
        self.avg = self.lens.mean() if len(docs) else 0.0
        df = Counter(term for tf in self.tfs for term in tf)
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        # inverted index: term -> list of (doc_id, tf)
        self.postings: dict[str, list[tuple[int, int]]] = {}
        for i, tf in enumerate(self.tfs):
            for t, c in tf.items():
                self.postings.setdefault(t, []).append((i, c))

    def scores(self, query: str) -> np.ndarray:
        s = np.zeros(len(self.tfs))
        for t in set(tokenize(query)):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i, c in self.postings[t]:
                denom = c + self.k1 * (1 - self.b + self.b * self.lens[i] / self.avg)
                s[i] += idf * c * (self.k1 + 1) / denom
        return s


class DenseIndex:
    """Sentence-transformer embeddings + exact cosine search with FAISS."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", device: str | None = None):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name, device=device)
        self.index = None

    def encode(self, texts: list[str], batch_size: int = 128) -> np.ndarray:
        return self.model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=False).astype("float32")

    def build(self, docs: list[str]) -> None:
        import faiss
        emb = self.encode(docs)
        self.index = faiss.IndexFlatIP(emb.shape[1])   # inner product == cosine on unit vectors
        self.index.add(emb)

    def search(self, query_emb: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        return self.index.search(query_emb.reshape(1, -1) if query_emb.ndim == 1 else query_emb, k)


def rrf(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Reciprocal Rank Fusion: score(d) = sum over rankers of 1 / (k + rank)."""
    score: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking):
            score[doc] = score.get(doc, 0.0) + 1.0 / (k + rank + 1)
    return sorted(score, key=score.get, reverse=True)


class HybridRetriever:
    def __init__(self, docs: list[str], dense: DenseIndex | None = None):
        self.docs = docs
        self.bm25 = BM25(docs)
        self.dense = dense or DenseIndex()
        self.dense.build(docs)

    def search(self, query: str, k: int = 5, mode: str = "hybrid", pool: int = 50) -> list[int]:
        if mode == "bm25":
            return list(np.argsort(-self.bm25.scores(query))[:k])
        _, ids = self.dense.search(self.dense.encode([query])[0], max(k, pool))
        dense_rank = [int(i) for i in ids[0] if i >= 0]
        if mode == "dense":
            return dense_rank[:k]
        bm25_rank = list(np.argsort(-self.bm25.scores(query))[:pool])
        return rrf([dense_rank, bm25_rank])[:k]
