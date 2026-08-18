#!/usr/bin/env python3
"""
Grouped-bar chart of chunking quality across retrievers (BM25 / Dense / Hybrid).

Shows the key interaction: which chunker wins depends on the retriever.

Usage:
  python plot_retrievers.py results/scifact_retrievers_k10.json
"""
import argparse
import json
import os
import re

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = {"bm25": "#2E5E8C", "dense": "#1E6B4F", "hybrid": "#C1440E"}


def short(name):
    return re.sub(r"\(.*?\)", "", name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("json_path")
    ap.add_argument("--metric", default="recall", choices=["recall", "ndcg", "mrr"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    data = json.load(open(args.json_path))
    rows = data["rows"]
    dataset = data.get("dataset", "")
    mkey = "mrr" if args.metric == "mrr" else next(k for k in rows[0] if k.startswith(args.metric + "@"))

    chunkers, retrievers = [], []
    for r in rows:
        if r["chunker"] not in chunkers:
            chunkers.append(r["chunker"])
        if r["retriever"] not in retrievers:
            retrievers.append(r["retriever"])
    vals = {(r["chunker"], r["retriever"]): r[mkey] for r in rows}

    n = len(chunkers)
    w = 0.8 / max(1, len(retrievers))
    x = np.arange(n)
    fig, ax = plt.subplots(figsize=(1.7 * n + 2, 5.2))
    for j, rk in enumerate(retrievers):
        ys = [vals.get((c, rk), 0) for c in chunkers]
        bars = ax.bar(x + j * w, ys, w, label=rk, color=COLORS.get(rk, "#888"),
                      edgecolor="white", linewidth=0.8)
        for b, y in zip(bars, ys):
            ax.text(b.get_x() + b.get_width() / 2, y + 0.005, f"{y:.2f}",
                    ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x + w * (len(retrievers) - 1) / 2)
    ax.set_xticklabels([short(c) for c in chunkers], fontsize=10)
    ax.set_ylabel(mkey, fontsize=11)
    ax.set_ylim(0, min(1.0, max(vals.values()) * 1.18))
    ax.set_title(f"Chunking quality by retriever — {dataset}", fontsize=12, fontweight="bold")
    ax.legend(title="retriever", fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()

    out = args.out or re.sub(r"\.json$", "", args.json_path) + f"_{args.metric}_bars.png"
    fig.savefig(out, dpi=150)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
