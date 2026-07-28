"""Retrieval over chunks, reduced to a document ranking for evaluation.

A query retrieves chunks; each chunk maps to its parent document; the ranking is
de-duplicated to distinct documents (first hit wins). This makes every dataset —
short-passage or long-document — evaluable under one doc-level protocol.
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


class BM25Retriever:
    name = "bm25"

    def __init__(self, pool=300):
        self.pool = pool
        self.chunks = None
        self.bm25 = None

    def index(self, chunks):
        from rank_bm25 import BM25Okapi
        self.chunks = chunks
        corpus = [c.text.lower().split() for c in chunks]
        self.bm25 = BM25Okapi(corpus)

    def search_docs(self, query, k):
        scores = self.bm25.get_scores(query.lower().split())
        n = len(scores)
        if n == 0:
            return []
        topn = min(max(self.pool, k), n)
        idx = np.argpartition(-scores, topn - 1)[:topn]
        idx = idx[np.argsort(-scores[idx])]
        return _dedup_docs(self.chunks, idx, k)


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

    def search_docs(self, query, k):
        if self.mat is None or len(self.chunks) == 0:
            return []
        q = self.embedder.encode([query])[0]
        scores = self.mat @ q
        n = len(scores)
        topn = min(max(self.pool, k), n)
        idx = np.argpartition(-scores, topn - 1)[:topn]
        idx = idx[np.argsort(-scores[idx])]
        return _dedup_docs(self.chunks, idx, k)
