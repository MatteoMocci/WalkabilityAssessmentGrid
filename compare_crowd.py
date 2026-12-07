"""CrowdLayer vs 5-class soft-label CE baseline, per modality, on identical folds.

Primary metric: macro-F1 of the argmax prediction (argmax_f1, soft confusion matrix vs both raters).
Decision rule (fixed before the runs): CrowdLayer is better for a modality when its mean
argmax_f1 is at least +0.01 above the baseline AND it is better in at least 7 of the 10 folds.
Secondary metrics are reported for context only (all on the argmax prediction, except the score
correlation which uses the expected rating).

Usage:
    python compare_crowd.py results/crowd --model swin_base

Writes <dir>/comparison.csv (one row per modality x metric), <dir>/comparison_folds.csv
(per-fold primary metric) and <dir>/comparison.txt (plain-text summary).
"""

import argparse
import csv
import json
import os

import numpy as np

VIEWS = [("street", "Street View"), ("aerial", "Aerial"), ("late", "Late fusion"), ("dual", "Dual encoder")]
PRIMARY = "argmax_f1"
# metric -> (label, higher is better)
METRICS = {
    "argmax_f1": ("Macro-F1", True),
    "argmax_qwk": ("QWK", True),
    "argmax_amae": ("MAE^M", False),
    "argmax_accuracy": ("Accuracy", True),
    "argmax_recall_1": ("Recall class 1", True),
    "argmax_recall_5": ("Recall class 5", True),
    "score_spearman": ("Spearman (expected score)", True),
}
MIN_GAIN, MIN_FOLDS, N_FOLDS = 0.01, 7, 10


def fold_metrics(run):
    """{fold: metrics dict} of the finished folds of a run directory."""
    out = {}
    for k in range(N_FOLDS):
        p = os.path.join(run, f"fold_{k}_metrics.json")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                out[k] = json.load(f)
    return out


def verdict(diff, n_better, n_folds):
    """Decision rule on the primary metric; incomplete runs get no verdict."""
    if n_folds < N_FOLDS:
        return f"incomplete ({n_folds}/{N_FOLDS} paired folds)"
    ok = np.mean(diff) >= MIN_GAIN and n_better >= MIN_FOLDS
    return "CrowdLayer better (rule met)" if ok else "rule not met"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir")
    ap.add_argument("--model", default="swin_base")
    args = ap.parse_args()

    rows, fold_rows, lines = [], [], [
        f"CrowdLayer (VW+B) vs 5-class soft-label CE, {args.model}",
        f"Rule: mean {METRICS[PRIMARY][0]} gain >= +{MIN_GAIN} and better in >= {MIN_FOLDS}/{N_FOLDS} folds",
        "Values: mean ± SD over folds; diff = CrowdLayer - CE; better = folds where CrowdLayer is better", ""]
    for view, label in VIEWS:
        ce = fold_metrics(os.path.join(args.out_dir, f"{view}_{args.model}_ce"))
        cr = fold_metrics(os.path.join(args.out_dir, f"{view}_{args.model}_crowd"))
        folds = sorted(set(ce) & set(cr))
        if not folds:
            lines += [f"{label}: no paired folds yet", ""]
            continue
        lines.append(f"{label} ({len(folds)} paired folds)")
        for m, (name, higher) in METRICS.items():
            a = np.array([ce[k][m] for k in folds], dtype=float)
            b = np.array([cr[k][m] for k in folds], dtype=float)
            diff = b - a
            better = int(np.sum(diff > 0) if higher else np.sum(diff < 0))
            sd = (lambda x: float(np.std(x, ddof=1)) if len(x) > 1 else 0.0)
            row = {"view": view, "metric": m, "label": name, "higher_is_better": higher,
                   "ce_mean": a.mean(), "ce_sd": sd(a), "crowd_mean": b.mean(), "crowd_sd": sd(b),
                   "diff_mean": diff.mean(), "folds_better": better, "n_folds": len(folds),
                   "verdict": verdict(diff, better, len(folds)) if m == PRIMARY else ""}
            rows.append(row)
            lines.append(f"  {name}: CE {a.mean():.3f} ± {sd(a):.3f}, CrowdLayer {b.mean():.3f} ± {sd(b):.3f}, "
                         f"diff {diff.mean():+.3f}, better {better}/{len(folds)}")
            if m == PRIMARY:
                fold_rows += [{"view": view, "fold": k, "ce": x, "crowd": y, "diff": y - x}
                              for k, x, y in zip(folds, a, b)]
        lines += [f"  -> {rows[-len(METRICS)]['verdict']}", ""]

    with open(os.path.join(args.out_dir, "comparison.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["view"])
        w.writeheader()
        for r in rows:
            w.writerow({k: f"{v:.4f}" if isinstance(v, float) else v for k, v in r.items()})
    with open(os.path.join(args.out_dir, "comparison_folds.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["view", "fold", "ce", "crowd", "diff"])
        w.writeheader()
        for r in fold_rows:
            w.writerow({k: f"{v:.4f}" if isinstance(v, float) else v for k, v in r.items()})
    text = "\n".join(lines)
    with open(os.path.join(args.out_dir, "comparison.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
