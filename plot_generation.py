#!/usr/bin/env python3
"""
Bar chart of downstream answer quality (EM / F1) per chunker, with retrieval
recall@k shown for reference.

Usage:
  python plot_generation.py results/hotpotqa_generation_hybrid_k5.json
"""
import argparse
import json
import re

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def short(name):
    return re.sub(r"\(.*?\)", "", name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("json_path")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    data = json.load(open(args.json_path))
    rows = sorted(data["rows"], key=lambda r: -r["F1"])
    dataset = data.get("dataset", "")
    retr = data.get("retriever", "")
    reck = next((k for k in rows[0] if k.startswith("recall@")), None)

    chunkers = [short(r["chunker"]) for r in rows]
    series = [("EM", [r["EM"] for r in rows], "#2E5E8C"),
              ("F1", [r["F1"] for r in rows], "#1E6B4F")]
    if reck:
        series.append((reck, [r[reck] for r in rows], "#B9C7D6"))

    n = len(chunkers)
    w = 0.8 / len(series)
    x = np.arange(n)
    fig, ax = plt.subplots(figsize=(1.7 * n + 2, 5.2))
    for j, (label, ys, color) in enumerate(series):
        bars = ax.bar(x + j * w, ys, w, label=label, color=color, edgecolor="white", linewidth=0.8)
        for b, y in zip(bars, ys):
            ax.text(b.get_x() + b.get_width() / 2, y + 0.006, f"{y:.2f}",
                    ha="center", va="bottom", fontsize=7.5)

    # highlight LeanChunk tick label
    labels = []
    for r in rows:
        labels.append(short(r["chunker"]))
    ax.set_xticks(x + w * (len(series) - 1) / 2)
    ax.set_xticklabels(labels, fontsize=10)
    for lab in ax.get_xticklabels():
        if "leanchunk" in lab.get_text():
            lab.set_fontweight("bold"); lab.set_color("#C1440E")

    ax.set_ylabel("score", fontsize=11)
    ax.set_ylim(0, max(max(s[1]) for s in series) * 1.22)
    ax.set_title(f"Downstream answer quality — {dataset} (retriever={retr})",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=9, ncol=len(series))
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()

    out = args.out or re.sub(r"\.json$", "", args.json_path) + "_bars.png"
    fig.savefig(out, dpi=150)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
