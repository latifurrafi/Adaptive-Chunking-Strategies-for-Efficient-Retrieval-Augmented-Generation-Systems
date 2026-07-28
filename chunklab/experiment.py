"""Run a chunker over a dataset and record quality + cost on one protocol."""
import time
import numpy as np

from .retrieval import BM25Retriever, DenseRetriever
from .metrics import evaluate
from .text import ntokens


def run_chunker(dataset, chunker, k=10, retriever="bm25", embedder=None, pool=300):
    t0 = time.perf_counter()
    chunks = chunker.chunk_docs(dataset.documents)
    t_chunk = time.perf_counter() - t0
    if not chunks:
        return None
    sizes = [ntokens(c.text) for c in chunks]

    if retriever == "dense":
        if embedder is None:
            from .embedding import STEmbedder
            embedder = STEmbedder()
        r = DenseRetriever(embedder, pool=pool)
    else:
        r = BM25Retriever(pool=pool)

    t1 = time.perf_counter()
    r.index(chunks)
    t_index = time.perf_counter() - t1

    eval_q = dataset.eval_queries()
    rankings, golds = {}, {}
    t2 = time.perf_counter()
    for q, gold in eval_q:
        rankings[q["qid"]] = r.search_docs(q["question"], k)
        golds[q["qid"]] = gold
    t_search = time.perf_counter() - t2

    m = evaluate(rankings, golds, k, dataset.qrels)
    m.update({
        "chunker": chunker.name,
        "n_chunks": len(chunks),
        "avg_tokens": round(float(np.mean(sizes)), 1),
        "chunk_time_s": round(t_chunk, 3),
        "index_time_s": round(t_index, 3),
        "search_time_s": round(t_search, 3),
        "n_docs": len(dataset.documents),
    })
    return m


def run(dataset, chunkers, k=10, retriever="bm25", embedder=None, pool=300, verbose=True):
    rows = []
    for ch in chunkers:
        if verbose:
            print(f"  [{dataset.name}] {ch.name} ...", flush=True)
        row = run_chunker(dataset, ch, k=k, retriever=retriever, embedder=embedder, pool=pool)
        if row:
            rows.append(row)
            if verbose:
                print(f"      recall@{k}={row[f'recall@{k}']:.3f}  ndcg@{k}={row[f'ndcg@{k}']:.3f} "
                      f" mrr={row['mrr']:.3f}  #chunks={row['n_chunks']}  chunk_time={row['chunk_time_s']}s",
                      flush=True)
    return rows
