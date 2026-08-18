#!/usr/bin/env python3
"""
Downstream RAG answer-quality eval: does the chunker change the ANSWER, not just
retrieval recall?

Pipeline per chunker (retriever + generator held constant):
  chunk -> index -> retrieve top-k chunk texts -> feed a small local LLM -> score
  the answer with SQuAD EM / token-F1 against gold answers.

Example:
  python run_generation.py --dataset qasper --retriever hybrid --k 5 --max-queries 200 \
      --chunkers fixed,recursive,sentence,semantic,leanchunk
"""
import argparse
import json
import os
import time

import pandas as pd

from chunklab.data import load_dataset, available_datasets
from chunklab.chunkers import build_chunker
from chunklab.embedding import STEmbedder
from chunklab.generation import LocalGenerator
from chunklab.retrieval import make_retriever, top_chunk_texts
from chunklab.answer_metrics import evaluate_answers
from chunklab.metrics import evaluate as eval_retrieval
from chunklab.text import ntokens

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def has_answer(q):
    return any((a or "").strip() for a in q.get("answers", []))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="qasper")
    ap.add_argument("--chunkers", default="fixed,recursive,sentence,semantic,leanchunk")
    ap.add_argument("--retriever", default="hybrid", choices=["bm25", "dense", "hybrid"])
    ap.add_argument("--k", type=int, default=5, help="chunks fed to the generator")
    ap.add_argument("--model", default="google/flan-t5-base")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--max-queries", type=int, default=200)
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--pool", type=int, default=300)
    args = ap.parse_args()

    if args.dataset not in available_datasets():
        print(f"dataset '{args.dataset}' not found. Available: {available_datasets()}")
        return

    ds = load_dataset(args.dataset)
    subset = [(q, gold) for q, gold in ds.eval_queries() if has_answer(q)][:args.max_queries]
    print(f"Dataset: {ds.name} | eval-queries-with-answers used: {len(subset)} "
          f"| retriever={args.retriever} | k={args.k} | model={args.model}")
    if not subset:
        print("No queries with free-text answers in this dataset — generation eval N/A.")
        return

    gen = LocalGenerator(model_name=args.model, max_new=args.max_new)
    print(f"Generator device: {gen.device}")
    embedder = STEmbedder() if args.retriever in ("dense", "hybrid") else None
    names = [c.strip() for c in args.chunkers.split(",") if c.strip()]
    rows = []

    for name in names:
        ch = build_chunker(name, embedder=embedder, max_tokens=args.max_tokens)
        print(f"\n[{ds.name}] chunker={ch.name}")
        t0 = time.perf_counter()
        chunks = ch.chunk_docs(ds.documents)
        t_chunk = time.perf_counter() - t0
        if not chunks:
            print("  (no chunks) skipped"); continue
        avg_tok = round(sum(ntokens(c.text) for c in chunks) / len(chunks), 1)

        r = make_retriever(args.retriever, embedder=embedder, pool=args.pool)
        r.index(chunks)

        prompts, golds, rankings, golds_map = [], [], {}, {}
        for q, gold in subset:
            contexts = top_chunk_texts(r, q["question"], args.k)
            prompts.append(gen.prompt(q["question"], contexts))
            golds.append(q["answers"])
            rankings[q["qid"]] = r.search_docs(q["question"], args.k)
            golds_map[q["qid"]] = gold

        tg = time.perf_counter()
        preds = gen.generate(prompts)
        gen_time = time.perf_counter() - tg

        am = evaluate_answers(preds, golds)
        rec = eval_retrieval(rankings, golds_map, args.k, ds.qrels)
        row = {"chunker": ch.name, "EM": round(am["EM"], 4), "F1": round(am["F1"], 4),
               f"recall@{args.k}": round(rec[f"recall@{args.k}"], 4),
               "n_chunks": len(chunks), "avg_tokens": avg_tok,
               "chunk_time_s": round(t_chunk, 2), "gen_time_s": round(gen_time, 1),
               "n_answered": am["n_answered"]}
        rows.append(row)
        print(f"  EM={row['EM']:.3f}  F1={row['F1']:.3f}  recall@{args.k}={row[f'recall@{args.k}']:.3f} "
              f" (chunk {row['chunk_time_s']}s, gen {row['gen_time_s']}s)")

    df = pd.DataFrame(rows).sort_values("F1", ascending=False).reset_index(drop=True)
    print("\n" + "=" * 92)
    print(f"DOWNSTREAM ANSWER QUALITY — {ds.name} (retriever={args.retriever}, k={args.k}, model={args.model})")
    print("=" * 92)
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(df.to_string(index=False))
    print("=" * 92)
    print("EM/F1 = answer quality (higher better). recall@k = retrieval, for reference.")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    stem = os.path.join(RESULTS_DIR, f"{ds.name}_generation_{args.retriever}_k{args.k}")
    df.to_csv(stem + ".csv", index=False)
    with open(stem + ".json", "w") as f:
        json.dump({"dataset": ds.name, "retriever": args.retriever, "k": args.k,
                   "model": args.model, "rows": rows}, f, indent=2)
    print(f"Saved: {stem}.csv / .json")


if __name__ == "__main__":
    main()
