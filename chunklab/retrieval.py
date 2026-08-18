"""Retrieval over chunks, reduced to a document ranking for evaluation.

A query retrieves chunks; each chunk maps to its parent document; the ranking is
de-duplicated to distinct documents (first hit wins). This makes every dataset —
short-passage or long-document — evaluable under one doc-level protocol.

Retrievers: BM25 (lexical), Dense (embeddings), Hybrid (reciprocal-rank fusion).
Each exposes `rank_chunks(query, n) -> [chunk_index, ...]` so Hybrid can fuse them.
"""
import numpy as np


def _dedup_docs(chunks, order, k):
    seen, docs = set(), []
    for i in order:
        did = chunks[i].doc_id
        if did not in seen:
            seen.add(did)
            docs.append(did)
            if len(docs) >= k:
                break
    return docs


def _top_indices(scores, n):
    m = len(scores)
    if m == 0:
        return []
    topn = min(n, m)
    idx = np.argpartition(-scores, topn - 1)[:topn]
    return idx[np.argsort(-scores[idx])].tolist()


class BM25Retriever:
    name = "bm25"

    def __init__(self, pool=300):
        self.pool = pool
        self.chunks = None
        self.bm25 = None

    def index(self, chunks):
        from rank_bm25 import BM25Okapi
        self.chunks = chunks
        self.bm25 = BM25Okapi([c.text.lower().split() for c in chunks])

    def rank_chunks(self, query, n):
        scores = self.bm25.get_scores(query.lower().split())
        return _top_indices(np.asarray(scores, dtype=np.float32), max(n, 1))

    def search_docs(self, query, k):
        return _dedup_docs(self.chunks, self.rank_chunks(query, self.pool), k)


class DenseRetriever:
    name = "dense"

    def __init__(self, embedder, pool=300):
        self.embedder = embedder
        self.pool = pool
        self.chunks = None
        self.mat = None

    def index(self, chunks):
        self.chunks = chunks
        self.mat = self.embedder.encode([c.text for c in chunks])   # (N, d), normalised

    def rank_chunks(self, query, n):
        if self.mat is None or len(self.chunks) == 0:
            return []
        q = self.embedder.encode([query])[0]
        return _top_indices(self.mat @ q, max(n, 1))

    def search_docs(self, query, k):
        return _dedup_docs(self.chunks, self.rank_chunks(query, self.pool), k)


class HybridRetriever:
    """Reciprocal-rank fusion of BM25 and dense chunk rankings.

    Accepts already-indexed bm25/dense retrievers (so chunking + encoding are not
    repeated), or builds them itself from an embedder.
    """
    name = "hybrid"

    def __init__(self, embedder=None, pool=300, rrf_k=60, bm25=None, dense=None):
        self.embedder = embedder
        self.pool = pool
        self.rrf_k = rrf_k
        self.bm25 = bm25
        self.dense = dense
        self.chunks = bm25.chunks if bm25 is not None else None

    def index(self, chunks):
        self.chunks = chunks
        if self.bm25 is None:
            self.bm25 = BM25Retriever(self.pool)
            self.bm25.index(chunks)
        if self.dense is None:
            self.dense = DenseRetriever(self.embedder, self.pool)
            self.dense.index(chunks)

    def rank_chunks(self, query, n):
        r1 = self.bm25.rank_chunks(query, n)
        r2 = self.dense.rank_chunks(query, n)
        fused = {}
        for rank, ci in enumerate(r1):
            fused[ci] = fused.get(ci, 0.0) + 1.0 / (self.rrf_k + rank + 1)
        for rank, ci in enumerate(r2):
            fused[ci] = fused.get(ci, 0.0) + 1.0 / (self.rrf_k + rank + 1)
        return sorted(fused, key=lambda c: -fused[c])[:n]

    def search_docs(self, query, k):
        return _dedup_docs(self.chunks, self.rank_chunks(query, self.pool), k)


def top_chunk_texts(retriever, query, k):
    """Top-k retrieved chunk *texts* (for feeding a generator) — not de-duplicated to docs."""
    return [retriever.chunks[i].text for i in retriever.rank_chunks(query, k)]


def make_retriever(kind, embedder=None, pool=300):
    if kind == "dense":
        return DenseRetriever(embedder, pool)
    if kind == "hybrid":
        return HybridRetriever(embedder=embedder, pool=pool)
    return BM25Retriever(pool)
