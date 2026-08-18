#!/usr/bin/env python3
"""
k-sweep robustness figure: F1 vs k, one line per chunker, one panel per dataset.

Usage:
  python plot_ksweep.py results/robustness.json
"""
import argparse
import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

STYLE = {   # color, marker, linewidth, zorder
    "leanchunk": ("#C1440E", "*", 2.6, 5),
    "semantic":  ("#6B2D5C", "D", 2.0, 4),
    "fixed":     ("#2E5E8C", "o", 1.6, 3),
    "recursive": ("#5B8CB0", "s", 1.6, 3),
    "sentence":  ("#1E6B4F", "^", 1.6, 3),
}


def family(name):
    return re.sub(r"\(.*?\)", "", name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("json_path")
    ap.add_argument("--metric", default="F1", choices=["F1", "EM"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    data = json.load(open(args.json_path))
    rows = data["rows"]
    datasets = []
    for r in rows:
        if r["dataset"] not in datasets:
            datasets.append(r["dataset"])
    ks = sorted({r["k"] for r in rows})

    fig, axes = plt.subplots(1, len(datasets), figsize=(6.2 * len(datasets), 5), squeeze=False)
    for ax, ds in zip(axes[0], datasets):
        chunkers = []
        for r in rows:
            if r["dataset"] == ds and r["chunker"] not in chunkers:
                chunkers.append(r["chunker"])
        for ch in chunkers:
            fam = family(ch)
            ys = [next(r[args.metric] for r in rows if r["dataset"] == ds and r["chunker"] == ch and r["k"] == k)
                  for k in ks]
            color, marker, lw, z = STYLE.get(fam, ("#888", "o", 1.5, 2))
            ax.plot(ks, ys, marker=marker, color=color, linewidth=lw, markersize=9 if fam == "leanchunk" else 6,
                    zorder=z, label=fam)
        ax.set_title(ds, fontsize=12, fontweight="bold")
        ax.set_xlabel("k (chunks fed to generator)", fontsize=10)
        ax.set_ylabel(args.metric, fontsize=10)
        ax.set_xticks(ks)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5)
    fig.suptitle(f"Downstream {args.metric} vs k — robustness across datasets", fontsize=13, fontweight="bold")
    fig.tight_layout()

    out = args.out or re.sub(r"\.json$", "", args.json_path) + f"_{args.metric}_ksweep.png"
    fig.savefig(out, dpi=150)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
