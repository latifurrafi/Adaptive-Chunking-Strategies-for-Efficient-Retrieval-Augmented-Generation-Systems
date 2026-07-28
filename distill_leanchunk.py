#!/usr/bin/env python3
"""
Distill the expensive semantic teacher into LeanChunk's tiny classifier, then
evaluate the distilled chunker against baselines + the teacher on the harness.

This operationalises the paper's core claim: reproduce the teacher's boundaries
(and downstream quality) with cheap CPU-only features and no transformer at
serving time.

Example
-------
  python distill_leanchunk.py --train-dataset qasper --eval-dataset qasper --max-train-docs 150
"""
import argparse
import os
import json
import pickle
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_fscore_support

from chunklab.data import load_dataset
from chunklab.embedding import STEmbedder
from chunklab.chunkers import SemanticChunker, LeanChunker, build_chunker
from chunklab.leanmodel import build_training_data, train_classifier, best_threshold, FEATURE_NAMES
from chunklab.experiment import run

BASE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE, "models")
RESULTS_DIR = os.path.join(BASE, "results")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-dataset", default="qasper")
    ap.add_argument("--eval-dataset", default="qasper")
    ap.add_argument("--max-train-docs", type=int, default=150)
    ap.add_argument("--max-eval-docs", type=int, default=None)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--pct", type=float, default=90.0, help="semantic teacher percentile threshold")
    ap.add_argument("--kind", default="gbdt", choices=["gbdt", "logreg"])
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--no-teacher-eval", action="store_true",
                    help="skip re-running the expensive teacher during evaluation")
    args = ap.parse_args()

    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    embedder = STEmbedder()
    teacher = SemanticChunker(embedder, threshold_pct=args.pct, max_tokens=args.max_tokens)

    # 1) silver labels from the teacher -------------------------------------
    print(f"[distill] building silver labels from teacher on {args.train_dataset} "
          f"(<= {args.max_train_docs} docs) ...")
    train_ds = load_dataset(args.train_dataset)
    cache = os.path.join(RESULTS_DIR, "cache",
                         f"silver_{args.train_dataset}_{args.max_train_docs}_p{int(args.pct)}.npz")
    t0 = time.perf_counter()
    X, y = build_training_data(train_ds.documents, teacher, max_docs=args.max_train_docs, cache_path=cache)
    print(f"[distill] gaps={X.shape[0]}  positives={int(y.sum())} "
          f"({100*y.mean():.1f}%)  in {time.perf_counter()-t0:.1f}s "
          f"({'cached' if os.path.exists(cache) else 'fresh'})")
    if X.shape[0] < 50 or y.sum() < 5:
        print("[distill] not enough labelled gaps; aborting.")
        return

    # 2) train + calibrate threshold + report boundary agreement ------------
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0,
                                          stratify=y if len(set(y)) > 1 else None)
    clf = train_classifier(Xtr, ytr, kind=args.kind)
    thr, _ = best_threshold(ytr, clf.predict_proba(Xtr)[:, 1])   # calibrate on train
    pred = (clf.predict_proba(Xte)[:, 1] >= thr).astype(int)     # evaluate on held-out
    p, r, f1, _ = precision_recall_fscore_support(yte, pred, average="binary", zero_division=0)
    print(f"[distill] calibrated threshold={thr:.2f}")
    print(f"[distill] boundary agreement vs teacher (held-out gaps): "
          f"P={p:.3f} R={r:.3f} F1={f1:.3f}")

    try:
        if hasattr(clf, "coef_"):
            imp = dict(zip(FEATURE_NAMES, np.round(clf.coef_[0], 3).tolist()))
            print(f"[distill] logreg weights: {imp}")
    except Exception:
        pass

    model_path = os.path.join(MODELS_DIR, f"leanchunk_{args.kind}_{args.train_dataset}.pkl")
    with open(model_path, "wb") as fh:
        pickle.dump(clf, fh)
    print(f"[distill] saved classifier -> {model_path}")

    # 3) evaluate distilled LeanChunk vs baselines + teacher -----------------
    print(f"\n[eval] on {args.eval_dataset} ...")
    eval_ds = load_dataset(args.eval_dataset, max_docs=args.max_eval_docs)
    chunkers = [build_chunker("fixed", max_tokens=args.max_tokens)]
    if not args.no_teacher_eval:
        chunkers.append(teacher)                             # expensive upper reference
    chunkers += [
        LeanChunker(threshold_pct=args.pct, max_tokens=args.max_tokens, use_structure=True),   # heuristic
        LeanChunker(max_tokens=args.max_tokens, use_structure=True,
                    classifier=clf, clf_threshold=thr),                                          # distilled (calibrated)
    ]
    rows = run(eval_ds, chunkers, k=args.k, retriever="bm25")

    df = pd.DataFrame(rows)
    cols = ["chunker", f"recall@{args.k}", f"ndcg@{args.k}", "mrr",
            "n_chunks", "avg_tokens", "chunk_time_s"]
    df = df[cols].sort_values(f"recall@{args.k}", ascending=False).reset_index(drop=True)
    print("\n" + "=" * 92)
    print(f"DISTILLATION RESULTS — train={args.train_dataset} eval={args.eval_dataset} "
          f"(boundary F1={f1:.3f})")
    print("=" * 92)
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(df.to_string(index=False))
    print("=" * 92)

    out = os.path.join(RESULTS_DIR, f"distill_{args.train_dataset}_to_{args.eval_dataset}.json")
    with open(out, "w") as fh:
        json.dump({"boundary_agreement": {"precision": p, "recall": r, "f1": f1},
                   "rows": rows}, fh, indent=2, default=float)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
