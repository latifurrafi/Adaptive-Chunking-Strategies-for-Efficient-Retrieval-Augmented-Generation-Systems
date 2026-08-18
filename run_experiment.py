#!/usr/bin/env python3
"""
Run the chunking benchmark on a dataset.

Examples
--------
  # cheap chunkers only (no model download), fast:
  python run_experiment.py --dataset scifact --chunkers fixed,recursive,sentence,leanchunk

  # add the expensive semantic teacher (downloads a MiniLM model on first use):
  python run_experiment.py --dataset scifact --chunkers fixed,recursive,sentence,semantic,leanchunk

  # cap the corpus for a quick smoke test:
  python run_experiment.py --dataset qasper --max-docs 100 --chunkers fixed,leanchunk
"""
import argparse
import json
import os
import sys

import pandas as pd

from chunklab.data import load_dataset, available_datasets
from chunklab.chunkers import build_chunker
from chunklab.experiment import run
from chunklab.embedding import STEmbedder

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def main():
    ap = argparse.ArgumentParser(description="Adaptive-chunking benchmark harness")
    ap.add_argument("--dataset", default="scifact")
    ap.add_argument("--chunkers", default="fixed,recursive,sentence,leanchunk",
                    help="comma list of: fixed,recursive,sentence,semantic,leanchunk")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--retriever", default="bm25", choices=["bm25", "dense", "hybrid"])
    ap.add_argument("--max-docs", type=int, default=None)
    ap.add_argument("--max-queries", type=int, default=None)
    ap.add_argument("--pool", type=int, default=300)
    args = ap.parse_args()

    avail = available_datasets()
    if args.dataset not in avail:
        print(f"dataset '{args.dataset}' not found. Available: {avail}")
        sys.exit(1)

    ds = load_dataset(args.dataset, max_docs=args.max_docs, max_queries=args.max_queries)
    n_eval = len(ds.eval_queries())
    print(f"Dataset: {ds.name} | docs={len(ds.documents)} | queries={len(ds.queries)} "
          f"| eval-queries(with gold in corpus)={n_eval} | qrels={'yes' if ds.qrels else 'no'}")
    if n_eval == 0:
        print("No evaluable queries (no gold documents in corpus for this dataset). "
              "This dataset is queries-only or needs a corpus attached — see DATASETS_README.md.")
        sys.exit(0)

    names = [c.strip() for c in args.chunkers.split(",") if c.strip()]
    embedder = STEmbedder() if ("semantic" in names or args.retriever == "dense") else None
    chunkers = [build_chunker(n, embedder=embedder, max_tokens=args.max_tokens) for n in names]

    print(f"Retriever: {args.retriever} | k={args.k} | max_tokens={args.max_tokens}\n")
    rows = run(ds, chunkers, k=args.k, retriever=args.retriever, embedder=embedder, pool=args.pool)

    df = pd.DataFrame(rows)
    qcol = f"recall@{args.k}"
    cols = ["chunker", f"recall@{args.k}", f"ndcg@{args.k}", "mrr",
            "n_chunks", "avg_tokens", "chunk_time_s", "search_time_s", "n_queries"]
    df = df[cols].sort_values(qcol, ascending=False).reset_index(drop=True)

    print("\n" + "=" * 96)
    print(f"RESULTS — {ds.name}  (retriever={args.retriever}, k={args.k})")
    print("=" * 96)
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(df.to_string(index=False))
    print("=" * 96)
    print("Quality = recall/ndcg/mrr (higher better).  Cost = n_chunks / chunk_time_s (lower better).")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    stem = os.path.join(RESULTS_DIR, f"{ds.name}_{args.retriever}_k{args.k}")
    df.to_csv(stem + ".csv", index=False)
    with open(stem + ".json", "w") as f:
        json.dump({"dataset": ds.name, "retriever": args.retriever, "k": args.k,
                   "max_tokens": args.max_tokens, "rows": rows}, f, indent=2)
    print(f"\nSaved: {stem}.csv  and  {stem}.json")


if __name__ == "__main__":
    main()
