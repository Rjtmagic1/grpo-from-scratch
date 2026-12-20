#!/usr/bin/env python
"""Plot training curves: python scripts/plot.py runs/a runs/b --out docs/curves.png"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PANELS = [("reward", "Mean reward"), ("accuracy", "Train accuracy"), ("kl", "KL to reference"),
          ("completion_len", "Completion length (tokens)"), ("entropy", "Policy entropy"),
          ("clip_frac", "Clip fraction")]


def smooth(y, k=10):
    y = np.asarray(y, float)
    return np.convolve(y, np.ones(k) / k, mode="valid") if len(y) >= k else y


def load(run):
    rows = [json.loads(l) for l in open(os.path.join(run, "metrics.jsonl"))]
    return [r for r in rows if "reward" in r], [r for r in rows if "eval/accuracy" in r]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="docs/curves.png")
    a = ap.parse_args()
    fig, axes = plt.subplots(2, 4, figsize=(18, 7))
    axes = axes.ravel()
    for run in a.runs:
        train, ev = load(run)
        name = os.path.basename(run.rstrip("/"))
        for ax, (key, title) in zip(axes, PANELS):
            xs = [r["step"] for r in train if key in r]
            ys = [r[key] for r in train if key in r]
            s = smooth(ys)
            ax.plot(xs[len(xs) - len(s):], s, label=name)
            ax.set_title(title); ax.set_xlabel("step")
        axes[6].plot([r["step"] for r in ev], [r["eval/accuracy"] for r in ev], marker="o", label=name)
        axes[6].set_title("Held-out accuracy (greedy)")
        axes[7].plot([r["step"] for r in ev], [r["eval/format_rate"] for r in ev], marker="o", label=name)
        axes[7].set_title("Held-out format rate")
    axes[0].legend()
    plt.tight_layout()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    plt.savefig(a.out, dpi=130)
    print("saved", a.out)


if __name__ == "__main__":
    main()
