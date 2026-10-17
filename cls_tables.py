"""Tables of the discretised image-classification runs: one table per number of levels,
rows = modality, columns = metrics (mean ± SD over the 10 spatial folds), as markdown and CSV.

Usage:
    python cls_tables.py results/classification --model swin_base
"""

import argparse
import csv
import glob
import json
import os

import numpy as np

VIEWS = [("street", "Street View"), ("aerial", "Aerial"), ("late", "Late fusion"), ("dual", "Dual encoder")]
LEVELS = {3: "1–2 / 2.5–3.5 / 4–5", 4: "1–1.5 / 2–2.5 / 3–3.5 / 4–5"}


def fold_metrics(run):
    rows = []
    for p in sorted(glob.glob(os.path.join(run, "fold_*_metrics.json"))):
        with open(p, encoding="utf-8") as f:
            rows.append(json.load(f))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir")
    ap.add_argument("--model", default="swin_base")
    args = ap.parse_args()
    md = ["# Discretised image classification", "",
          "Classes = bins of the mean of the two ratings. Mean ± SD over the 10 spatial folds; argmax decision. "
          "Majority = accuracy of always predicting the most frequent class of the test fold.", ""]
    rows_csv = [["levels", "modality", "metric", "mean", "sd", "n_folds"]]
    for k, bins in LEVELS.items():
        metrics = [("accuracy", "Accuracy"), ("f1", "Macro-F1"), ("qwk", "QWK"), ("amae", "MAE^M"),
                   ("one_off_accuracy", "Within-1")] + [(f"recall_{c}", f"Recall {c}") for c in range(1, k + 1)] \
                  + [("majority_accuracy", "Majority")]
        md += [f"## {k} levels ({bins})", "", "| Modality | " + " | ".join(l for _, l in metrics) + " |",
               "|---|" + "---|" * len(metrics)]
        for view, name in VIEWS:
            folds = fold_metrics(os.path.join(args.out_dir, f"{view}_{args.model}_cls{k}"))
            cells = []
            for key, label in metrics:
                vals = np.array([m[key] for m in folds if key in m], dtype=float)
                vals = vals[~np.isnan(vals)]
                if len(vals):
                    sd = vals.std(ddof=1) if len(vals) > 1 else 0.0
                    cells.append(f"{vals.mean():.3f} ± {sd:.3f}")
                    rows_csv.append([k, name, label, f"{vals.mean():.4f}", f"{sd:.4f}", len(vals)])
                else:
                    cells.append("-")
            md.append(f"| {name} | " + " | ".join(cells) + " |")
        md.append("")
    with open(os.path.join(args.out_dir, "tables.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    with open(os.path.join(args.out_dir, "tables.csv"), "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows_csv)
    print("\n".join(md))


if __name__ == "__main__":
    main()
