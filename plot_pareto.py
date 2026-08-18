#!/usr/bin/env python3
"""
Plot the quality-vs-cost Pareto frontier from a results JSON (Figure A in the plan).

Usage:
  python plot_pareto.py results/qasper_bm25_k10.json
  python plot_pareto.py results/qasper_bm25_k10.json --quality ndcg --cost n_chunks
"""
import argparse
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def pareto_front(points):
    """Indices on the upper-left frontier: max quality (y) for min cost (x)."""
    order = sorted(range(len(points)), key=lambda i: (points[i][0], -points[i][1]))
    front, best_q = [], -1e9
    for i in order:
        if points[i][1] >= best_q:
            best_q = points[i][1]
            front.append(i)
    return set(front)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("json_path")
    ap.add_argument("--quality", default="recall", choices=["recall", "ndcg", "mrr", "f1", "em"])
    ap.add_argument("--cost", default="chunk_time_s", choices=["chunk_time_s", "n_chunks", "avg_tokens"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    data = json.load(open(args.json_path))
    rows = data["rows"]
    dataset = data.get("dataset", os.path.basename(args.json_path))

    # resolve the quality column (recall@k / ndcg@k / mrr / F1 / EM)
    if args.quality in ("recall", "ndcg"):
        qkey = next(k for k in rows[0] if k.startswith(args.quality + "@"))
    elif args.quality == "f1":
        qkey = "F1"
    elif args.quality == "em":
        qkey = "EM"
    else:
        qkey = "mrr"
    labels = [r["chunker"] for r in rows]
    ys = [r[qkey] for r in rows]
    xs = [r[args.cost] for r in rows]

    front = pareto_front(list(zip(xs, ys)))

    fig, ax = plt.subplots(figsize=(8, 5.5))
    for i, name in enumerate(labels):
        is_lean = "leanchunk" in name
        is_teacher = "semantic" in name
        color = "#C1440E" if is_lean else ("#6B2D5C" if is_teacher else "#2E5E8C")
        marker = "*" if is_lean else ("D" if is_teacher else "o")
        size = 320 if is_lean else (130 if is_teacher else 90)
        ax.scatter(xs[i], ys[i], s=size, c=color, marker=marker, zorder=3,
                   edgecolors="white", linewidths=1.2)
        ax.annotate(name, (xs[i], ys[i]), xytext=(7, 6), textcoords="offset points",
                    fontsize=9, fontweight="bold" if (is_lean or is_teacher) else "normal")

    fx = sorted([i for i in front], key=lambda i: xs[i])
    ax.plot([xs[i] for i in fx], [ys[i] for i in fx], "--", color="#888", lw=1.2,
            zorder=1, label="Pareto frontier")

    ax.set_xlabel(f"Cost  →  {args.cost}  (lower is better)", fontsize=11)
    ax.set_ylabel(f"Quality  →  {qkey}  (higher is better)", fontsize=11)
    ax.set_title(f"Chunking quality vs cost — {dataset}\n(★ LeanChunk  ◆ Semantic teacher)",
                 fontsize=12, fontweight="bold")
    if args.cost == "chunk_time_s" and min(xs) > 0:
        ax.set_xscale("log")
        ax.set_xlabel("Cost  →  chunk time (s, log scale)  (lower is better)", fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()

    out = args.out or re.sub(r"\.json$", "", args.json_path) + f"_pareto_{args.quality}.png"
    fig.savefig(out, dpi=150)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
