"""Reshape the 3-class classification grid into the input of glmm_walk.R (one row per view x backbone x fold).

Metrics are computed from each fold's test predictions after the class boosts tuned on that fold's
validation predictions (macro-F1), as in cls_grid_tables.py. Views use the names glmm_walk.R expects:
street, aerial, combined (= late fusion), dual.

Usage:
    python tools/make_cls_grid_glmm_input.py --grid results/cls_grid --out results/cls_grid/significance/cls_grid_metrics_by_mode_fold.csv
"""

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cls_grid_tables import BACKBONES, run_metrics  # noqa: E402
from cls_thresholds import folds_of  # noqa: E402

VIEWS = {"street": "street", "aerial": "aerial", "late": "combined", "dual": "dual"}
METRICS = ["accuracy", "f1", "qwk", "amae", "recall"]  # amae = macro-averaged MAE (MAE^M)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", default=os.path.join("results", "cls_grid"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = []
    for view, mode in VIEWS.items():
        for b, _ in BACKBONES:
            run = os.path.join(args.grid, f"{view}_{b}_cls3")
            _, boosted = run_metrics(run)
            for k, m in zip(sorted(folds_of(run)), boosted):
                rows.append({"mode": mode, "model": b, "fold": k, **{x: m[x] for x in METRICS}})
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["mode", "model", "fold"] + METRICS)
        w.writeheader()
        w.writerows(rows)
    print(f"{args.out}: {len(rows)} rows ({len(VIEWS)} views x {len(BACKBONES)} backbones x folds)")


if __name__ == "__main__":
    main()
