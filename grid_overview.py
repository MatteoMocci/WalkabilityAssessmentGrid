"""One-page overview of the backbone x view grid from each run's metrics_by_fold.csv.

For each key metric, prints a backbone x view matrix (mean over folds) and writes it to
<grid>/overview.txt as plain fixed-width text.

Usage:
    python grid_overview.py results/grid
"""

import argparse
import csv
import os

import numpy as np

BACKBONES = ["swin_base", "vit_base", "deit_base", "vgg16", "googlenet", "alexnet"]
VIEWS = ["street", "aerial", "avg", "late", "dual"]
METRICS = [("qwk", "QWK, 0.5 rule"), ("tuned_qwk", "QWK, tuned thresholds"),
           ("mean_absolute_error", "MAE, 0.5 rule"), ("one_off_accuracy", "Within-one accuracy, 0.5 rule"),
           ("score_spearman", "Spearman, continuous score"), ("cum_bce", "Cumulative BCE")]


def load(grid, view, backbone):
    """{metric: (mean, sample SD)} over folds at full precision, from the run's metrics_by_fold.csv."""
    path = os.path.join(grid, f"{view}_{backbone}_ordinal", "metrics_by_fold.csv")
    if not os.path.exists(path):
        return None
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for key in {k for k, _ in METRICS} | {"accuracy", "qwk", "one_off_accuracy", "mean_absolute_error",
                                          "tuned_qwk", "score_spearman"}:
        vals = np.array([float(r[key]) for r in rows if r.get(key) not in (None, "")], dtype=float)
        vals = vals[~np.isnan(vals)]
        if len(vals):
            out[key] = (float(vals.mean()), float(vals.std(ddof=1)) if len(vals) > 1 else 0.0)
    return out


TABLE_VIEWS = [("street", "Street View"), ("aerial", "Aerial"), ("late", "Late fusion"), ("dual", "Dual encoder")]
TABLE_METRICS = [("accuracy", "Accuracy"), ("qwk", "QWK"), ("one_off_accuracy", "Within-1"),
                 ("mean_absolute_error", "MAE"), ("tuned_qwk", "QWK (tuned)"), ("score_spearman", "Spearman")]
BACKBONE_NAMES = {"swin_base": "Swin-B", "vit_base": "ViT-B", "deit_base": "DeiT-B", "vgg16": "VGG16",
                  "googlenet": "GoogLeNet", "alexnet": "AlexNet"}


def write_tables(grid):
    """One table per view (rows: backbones, columns: metrics, mean ± SD over folds), as markdown and CSV."""
    md = ["# Backbone grid: one table per view", "",
          "Mean ± SD over 10 spatial folds. Accuracy, QWK, Within-1 and MAE: predicted class (0.5 rule) against "
          "both raters; QWK (tuned): thresholds tuned on the validation fold; Spearman: continuous score vs "
          "mean rating. Human reference (rater vs rater): Accuracy 0.306, QWK 0.342, Within-1 0.742, MAE 1.030.", ""]
    rows_csv = [["view", "backbone"] + [f"{lab} {stat}" for _, lab in TABLE_METRICS for stat in ("mean", "sd")]]
    for view, vname in TABLE_VIEWS:
        md += [f"## {vname}", "", "| Backbone | " + " | ".join(lab for _, lab in TABLE_METRICS) + " |",
               "|---|" + "---|" * len(TABLE_METRICS)]
        for b in BACKBONES:
            d = load(grid, view, b) or {}
            md.append(f"| {BACKBONE_NAMES[b]} | " + " | ".join(
                f"{d[k][0]:.3f} ± {d[k][1]:.3f}" if k in d else "-" for k, _ in TABLE_METRICS) + " |")
            rows_csv.append([vname, BACKBONE_NAMES[b]] + [f"{d[k][i]:.4f}" if k in d else ""
                                                          for k, _ in TABLE_METRICS for i in (0, 1)])
        md.append("")
    with open(os.path.join(grid, "tables.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    with open(os.path.join(grid, "tables.csv"), "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows_csv)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("grid")
    args = ap.parse_args()
    data = {(v, b): load(args.grid, v, b) for v in VIEWS for b in BACKBONES}
    lines = ["Backbone x view overview (mean ± SD over 10 spatial folds; avg = average of street-only and "
             "aerial-only probabilities)", ""]
    for key, label in METRICS:
        lines.append(label)
        lines.append(f"  {'':10s}" + "".join(f"{v:>16s}" for v in VIEWS))
        for b in BACKBONES:
            cells = []
            for v in VIEWS:
                d = data[(v, b)]
                cells.append(f"{d[key][0]:.3f} ± {d[key][1]:.3f}" if d and key in d else "-")
            lines.append(f"  {b:10s}" + "".join(f"{c:>16s}" for c in cells))
        lines.append("")
    text = "\n".join(lines)
    with open(os.path.join(args.grid, "overview.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)
    write_tables(args.grid)


if __name__ == "__main__":
    main()
