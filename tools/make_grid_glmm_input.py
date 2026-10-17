"""Reshape the backbone x view grid into the input of glmm_walk.R (one row per view x backbone x fold).

Views use the names glmm_walk.R expects: street, aerial, combined (= late fusion), dual.
The averaged view is left out (it is not a trained model). loss is the single level "ordinal".

Usage:
    python tools/make_grid_glmm_input.py --grid results/grid --out results/report/08_significance/grid_metrics_by_mode_fold.csv
"""

import argparse
import csv
import os

BACKBONES = ["swin_base", "vit_base", "deit_base", "vgg16", "googlenet", "alexnet"]
VIEWS = {"street": "street", "aerial": "aerial", "late": "combined", "dual": "dual"}
METRICS = ["accuracy", "qwk", "tuned_qwk", "mean_absolute_error", "one_off_accuracy", "f1", "score_spearman"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", default=os.path.join("results", "grid"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = []
    for view, mode in VIEWS.items():
        for b in BACKBONES:
            path = os.path.join(args.grid, f"{view}_{b}_ordinal", "metrics_by_fold.csv")
            with open(path, newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    rows.append({"mode": mode, "model": b, "loss": "ordinal", "fold": int(r["fold"]),
                                 **{m: r[m] for m in METRICS}})
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["mode", "model", "loss", "fold"] + METRICS)
        w.writeheader()
        w.writerows(rows)
    print(f"{args.out}: {len(rows)} rows ({len(VIEWS)} views x {len(BACKBONES)} backbones x folds)")


if __name__ == "__main__":
    main()
