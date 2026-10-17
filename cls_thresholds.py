"""Class boosts for the discretised classification runs, tuned on validation (no retraining).

The predicted class is argmax_c (w_c * p_c): class 2 keeps w = 1, the boosts w_1 and w_3 (or every
class except the most frequent one, for other numbers of classes) are chosen on each fold's
validation predictions to maximise macro-F1 (or accuracy), then applied to the fold's test predictions.

Usage:
    python cls_thresholds.py RUN_DIR [RUN_DIR ...] --out results/classification/thresholds.md
A run may be given as several folders whose folds together make the 10 folds (joined with +).
"""

import argparse
import csv
import glob
import os
import re

import numpy as np

from metrics_utils import classification_metrics

GRID = np.round(np.arange(0.5, 3.001, 0.05), 2)


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    k = sum(1 for c in rows[0] if c.startswith("prob_"))
    probs = np.array([[float(r[f"prob_{j}"]) for j in range(1, k + 1)] for r in rows])
    return probs, np.array([int(r["label"]) for r in rows])


def decide(probs, w):
    return (probs * w).argmax(axis=1) + 1


def tune(probs, labels, objective, fixed):
    """Coordinate search of the boosts (the fixed class stays at 1) maximising the objective."""
    k = probs.shape[1]
    w = np.ones(k)
    best = classification_metrics(decide(probs, w), labels, k)[objective]
    for _ in range(3):
        for c in range(k):
            if c == fixed:
                continue
            for g in GRID:
                trial = w.copy()
                trial[c] = g
                score = classification_metrics(decide(probs, trial), labels, k)[objective]
                if score > best + 1e-9:
                    best, w = score, trial
    return w


def folds_of(spec):
    """{fold: folder} for a run given as one folder or several joined with +."""
    out = {}
    for d in spec.split("+"):
        for p in glob.glob(os.path.join(d, "fold_*_preds.csv")):
            if "_val_" not in p:
                out[int(re.search(r"fold_(\d+)_preds", p).group(1))] = d
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--objective", choices=["f1", "accuracy"], default="f1")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    keys = [("accuracy", "Accuracy"), ("f1", "Macro-F1"), ("qwk", "QWK"),
            ("recall_1", "Recall 1"), ("recall_2", "Recall 2"), ("recall_3", "Recall 3")]
    lines = [f"Class boosts tuned on each fold's validation predictions (objective: {args.objective}); "
             "mean ± SD over folds", "",
             "| Run | Decision | " + " | ".join(l for _, l in keys) + " | Boosts (mean over folds) |",
             "|---|---|" + "---|" * len(keys) + "---|"]
    for spec in args.runs:
        folds = folds_of(spec)
        before, after, boosts = [], [], []
        for k, d in sorted(folds.items()):
            vp, vl = read(os.path.join(d, f"fold_{k}_val_preds.csv"))
            tp, tl = read(os.path.join(d, f"fold_{k}_preds.csv"))
            n = tp.shape[1]
            fixed = int(np.bincount(vl - 1, minlength=n).argmax())  # most frequent class keeps w = 1
            w = tune(vp, vl, args.objective, fixed)
            boosts.append(w)
            before.append(classification_metrics(decide(tp, np.ones(n)), tl, n))
            after.append(classification_metrics(decide(tp, w), tl, n))
        name = os.path.basename(os.path.normpath(spec.split("+")[0]))
        for label, res in (("argmax", before), ("tuned boosts", after)):
            cells = []
            for key, _ in keys:
                v = np.array([r.get(key, np.nan) for r in res], dtype=float)
                cells.append(f"{np.nanmean(v):.3f} ± {np.nanstd(v, ddof=1):.3f}")
            bst = " / ".join(f"{x:.2f}" for x in np.mean(boosts, axis=0)) if label != "argmax" else ""
            lines.append(f"| {name} ({len(folds)} folds) | {label} | " + " | ".join(cells) + f" | {bst} |")
    text = "\n".join(lines)
    print(text)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
