#!/usr/bin/env python3
"""
Robustness sweep for the downstream answer-quality result:
  datasets x chunkers x k  ->  EM / F1  (retriever + generator held constant).

Efficient: each (dataset, chunker) is chunked ONCE and encoded ONCE; the top-`pool`
ranking is computed ONCE per query and re-sliced for every k — only generation repeats.

Example:
  python run_robustness.py --datasets hotpotqa,msmarco --ks 3,5,10 --max-queries 150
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
from chunklab.retrieval import make_retriever
from chunklab.generation import LocalGenerator
from chunklab.answer_metrics import evaluate_answers
from chunklab.metrics import recall_at_k
from chunklab.text import ntokens

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def has_answer(q):
    for a in q.get("answers", []):
        a = (a or "").strip()
        if a and a.lower() != "no answer present.":
            return True
    return False


def dedup_docs(chunks, idx, k):
    seen, docs = set(), []
    for i in idx:
        d = chunks[i].doc_id
        if d not in seen:
            seen.add(d)
            docs.append(d)
            if len(docs) >= k:
                break
    return docs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="hotpotqa,msmarco")
    ap.add_argument("--chunkers", default="fixed,recursive,sentence,semantic,leanchunk")
    ap.add_argument("--ks", default="3,5,10")
    ap.add_argument("--retriever", default="hybrid", choices=["bm25", "dense", "hybrid"])
    ap.add_argument("--model", default="google/flan-t5-base")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--max-queries", type=int, default=150)
    ap.add_argument("--max-input", type=int, default=4096, help="generator context window to use")
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--pool", type=int, default=300)
    ap.add_argument("--tag", default="robustness")
    args = ap.parse_args()

    ks = [int(x) for x in args.ks.split(",")]
    datasets = [d.strip() for d in args.datasets.split(",")]
    chunker_names = [c.strip() for c in args.chunkers.split(",")]

    gen = LocalGenerator(model_name=args.model, max_input=args.max_input, max_new=args.max_new)
    print(f"Generator device: {gen.device} | model={args.model} | max_input={args.max_input}", flush=True)
    embedder = STEmbedder()
    rows = []

    for dsname in datasets:
        if dsname not in available_datasets():
            print(f"  dataset '{dsname}' not found; skip", flush=True)
            continue
        ds = load_dataset(dsname)
        subset = [(q, gold) for q, gold in ds.eval_queries() if has_answer(q)][:args.max_queries]
        print(f"\n=== {dsname}: {len(subset)} answerable queries | retriever={args.retriever} ===", flush=True)
        if not subset:
            print("  no answerable queries; skip", flush=True)
            continue

        for name in chunker_names:
            ch = build_chunker(name, embedder=embedder, max_tokens=args.max_tokens)
            t0 = time.perf_counter()
            chunks = ch.chunk_docs(ds.documents)
            t_chunk = time.perf_counter() - t0
            if not chunks:
                continue
            avg_tok = round(sum(ntokens(c.text) for c in chunks) / len(chunks), 1)
            r = make_retriever(args.retriever, embedder=embedder, pool=args.pool)
            r.index(chunks)
            print(f"  [{dsname}/{ch.name}] {len(chunks)} chunks, avg {avg_tok} tok, chunk {t_chunk:.1f}s", flush=True)

            pooled = [r.rank_chunks(q["question"], args.pool) for q, _ in subset]  # rank once per query

            for k in ks:
                prompts, golds, recalls = [], [], []
                for (q, gold), idx in zip(subset, pooled):
                    prompts.append(gen.prompt(q["question"], [r.chunks[i].text for i in idx[:k]]))
                    golds.append(q["answers"])
                    recalls.append(recall_at_k(dedup_docs(r.chunks, idx, k), gold, k))
                preds = gen.generate(prompts)
                am = evaluate_answers(preds, golds)
                row = {"dataset": dsname, "chunker": ch.name, "k": k,
                       "EM": round(am["EM"], 4), "F1": round(am["F1"], 4),
                       "cover": round(am["cover"], 4),
                       "recall@k": round(float(np.mean(recalls)), 4),
                       "n_chunks": len(chunks), "avg_tokens": avg_tok,
                       "chunk_time_s": round(t_chunk, 2), "n_queries": len(subset)}
                rows.append(row)
                print(f"    k={k:2d}: F1={row['F1']:.3f}  cover={row['cover']:.3f}  EM={row['EM']:.3f} "
                      f" recall@{k}={row['recall@k']:.3f}", flush=True)

    df = pd.DataFrame(rows)
    for dsname in datasets:
        sub = df[df.dataset == dsname]
        if sub.empty:
            continue
        for metric in ("F1", "cover"):
            print("\n" + "=" * 78)
            print(f"{metric} by chunker x k — {dsname}")
            print("=" * 78)
            piv = sub.pivot_table(index="chunker", columns="k", values=metric).sort_values(ks[-1], ascending=False)
            print(piv.round(4).to_string())
    print("=" * 78)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    stem = os.path.join(RESULTS_DIR, args.tag)
    df.to_csv(stem + ".csv", index=False)
    with open(stem + ".json", "w") as f:
        json.dump({"datasets": datasets, "ks": ks, "model": args.model,
                   "retriever": args.retriever, "rows": rows}, f, indent=2)
    print(f"\nSaved: {stem}.csv / .json", flush=True)


if __name__ == "__main__":
    main()
