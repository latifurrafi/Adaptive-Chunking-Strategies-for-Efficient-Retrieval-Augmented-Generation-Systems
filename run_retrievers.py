#!/usr/bin/env python3
"""
Evaluate every chunker under BM25 / Dense / Hybrid retrieval in one pass.

Efficient by design: each chunker is applied ONCE and its chunks are encoded ONCE;
BM25, dense and hybrid (RRF of the two) are then evaluated on the same chunks — so
the expensive semantic chunker and the dense encoder are not repeated per retriever.

Example:
  python run_retrievers.py --dataset qasper --chunkers fixed,recursive,sentence,semantic,leanchunk
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd

from chunklab.data import load_dataset, available_datasets
from chunklab.chunkers import build_chunker
from chunklab.embedding import STEmbedder
from chunklab.retrieval import BM25Retriever, DenseRetriever, HybridRetriever
from chunklab.metrics import evaluate
from chunklab.text import ntokens

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def eval_retriever(r, eval_q, k, qrels):
    rankings, golds = {}, {}
    t = time.perf_counter()
    for q, gold in eval_q:
        rankings[q["qid"]] = r.search_docs(q["question"], k)
        golds[q["qid"]] = gold
    dt = time.perf_counter() - t
    m = evaluate(rankings, golds, k, qrels)
    m["search_time_s"] = round(dt, 2)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="scifact")
    ap.add_argument("--chunkers", default="fixed,recursive,sentence,semantic,leanchunk")
    ap.add_argument("--retrievers", default="bm25,dense,hybrid")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--max-docs", type=int, default=None)
    ap.add_argument("--pool", type=int, default=300)
    args = ap.parse_args()

    if args.dataset not in available_datasets():
        print(f"dataset '{args.dataset}' not found. Available: {available_datasets()}")
        return

    ds = load_dataset(args.dataset, max_docs=args.max_docs)
    eval_q = ds.eval_queries()
    print(f"Dataset: {ds.name} | docs={len(ds.documents)} | eval-queries={len(eval_q)} "
          f"| qrels={'yes' if ds.qrels else 'no'}")
    if not eval_q:
        print("No evaluable queries for this dataset.")
        return

    retrievers = [r.strip() for r in args.retrievers.split(",") if r.strip()]
    chunker_names = [c.strip() for c in args.chunkers.split(",") if c.strip()]
    embedder = STEmbedder()
    qcol = f"recall@{args.k}"
    rows = []

    for name in chunker_names:
        ch = build_chunker(name, embedder=embedder, max_tokens=args.max_tokens)
        print(f"\n[{ds.name}] chunker={ch.name}")
        t0 = time.perf_counter()
        chunks = ch.chunk_docs(ds.documents)
        t_chunk = time.perf_counter() - t0
        if not chunks:
            print("  (no chunks) skipped")
            continue
        avg_tok = round(float(np.mean([ntokens(c.text) for c in chunks])), 1)
        print(f"  chunked: {len(chunks)} chunks, avg {avg_tok} tok, in {t_chunk:.2f}s")

        bm25 = BM25Retriever(pool=args.pool)
        bm25.index(chunks)
        dense = None
        t_dense = 0.0
        if "dense" in retrievers or "hybrid" in retrievers:
            dense = DenseRetriever(embedder, pool=args.pool)
            t1 = time.perf_counter()
            dense.index(chunks)
            t_dense = time.perf_counter() - t1
            print(f"  dense-encoded {len(chunks)} chunks in {t_dense:.1f}s")

        pool = {"bm25": bm25, "dense": dense,
                "hybrid": HybridRetriever(bm25=bm25, dense=dense, pool=args.pool) if dense else None}

        for rk in retrievers:
            r = pool.get(rk)
            if r is None:
                continue
            m = eval_retriever(r, eval_q, args.k, ds.qrels)
            row = {"dataset": ds.name, "chunker": ch.name, "retriever": rk,
                   qcol: round(m[qcol], 4), f"ndcg@{args.k}": round(m[f"ndcg@{args.k}"], 4),
                   "mrr": round(m["mrr"], 4), "n_chunks": len(chunks), "avg_tokens": avg_tok,
                   "chunk_time_s": round(t_chunk, 3), "dense_index_s": round(t_dense, 1)}
            rows.append(row)
            print(f"    {rk:6s}  recall@{args.k}={row[qcol]:.3f}  ndcg={row[f'ndcg@{args.k}']:.3f}  mrr={row['mrr']:.3f}")

    df = pd.DataFrame(rows)
    print("\n" + "=" * 92)
    print(f"QUALITY ({qcol}) — rows=chunker, cols=retriever   [{ds.name}]")
    print("=" * 92)
    pivot = df.pivot_table(index="chunker", columns="retriever", values=qcol)
    pivot = pivot.reindex(columns=[r for r in retrievers if r in pivot.columns])
    with pd.option_context("display.width", 200):
        print(pivot.round(4).to_string())
    print("=" * 92)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    stem = os.path.join(RESULTS_DIR, f"{ds.name}_retrievers_k{args.k}")
    df.to_csv(stem + ".csv", index=False)
    with open(stem + ".json", "w") as f:
        json.dump({"dataset": ds.name, "k": args.k, "rows": rows}, f, indent=2)
    print(f"Saved: {stem}.csv / .json")


if __name__ == "__main__":
    main()
