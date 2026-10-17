"""Tables of the 3-class classification grid with tuned class boosts: one table per modality,
rows = backbones, columns = metrics (mean ± SD over the 10 spatial folds), as markdown and CSV.

Boosts are tuned on each fold's validation predictions (macro-F1) and applied to its test predictions
(see cls_thresholds.py). A second file gives the plain argmax results for reference.

Usage:
    python cls_grid_tables.py results/cls_grid
"""

import argparse
import csv
import os

import numpy as np

from cls_thresholds import decide, folds_of, read, tune
from metrics_utils import classification_metrics

BACKBONES = [("swin_base", "Swin-B"), ("vit_base", "ViT-B"), ("deit_base", "DeiT-B"), ("vgg16", "VGG16"),
             ("googlenet", "GoogLeNet"), ("alexnet", "AlexNet")]
VIEWS = [("street", "Street View"), ("aerial", "Aerial"), ("late", "Late fusion"), ("dual", "Dual encoder")]
KEYS = [("accuracy", "Accuracy"), ("one_off_accuracy", "Within-1"), ("f1", "Macro-F1"), ("qwk", "QWK"), ("amae", "MAE^M"),
        ("recall", "Recall")]


def run_metrics(run):
    """Per-fold test metrics with argmax and with boosts tuned on the fold's validation predictions."""
    plain, boosted = [], []
    for k, d in sorted(folds_of(run).items()):
        vp, vl = read(os.path.join(d, f"fold_{k}_val_preds.csv"))
        tp, tl = read(os.path.join(d, f"fold_{k}_preds.csv"))
        n = tp.shape[1]
        w = tune(vp, vl, "f1", int(np.bincount(vl - 1, minlength=n).argmax()))
        plain.append(classification_metrics(decide(tp, np.ones(n)), tl, n))
        boosted.append(classification_metrics(decide(tp, w), tl, n))
    return plain, boosted


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("grid")
    args = ap.parse_args()
    results = {}
    for view, _ in VIEWS:
        for b, _ in BACKBONES:
            run = os.path.join(args.grid, f"{view}_{b}_cls3")
            if os.path.isdir(run) and folds_of(run):
                results[(view, b)] = run_metrics(run)
    for which, fname, title in ((1, "tables.md", "with class boosts tuned on validation (macro-F1)"),
                                (0, "tables_argmax.md", "plain argmax (no boosts), for reference")):
        md = [f"# 3-class classification grid, {title}", "",
              "Mean ± SD over the 10 spatial folds. Classes: mean rating 1–2 / 2.5–3.5 / 4–5.", ""]
        rows = [["modality", "backbone"] + [f"{l} {s}" for _, l in KEYS for s in ("mean", "sd")]]
        for view, vname in VIEWS:
            md += [f"## {vname}", "", "| Backbone | " + " | ".join(l for _, l in KEYS) + " |",
                   "|---|" + "---|" * len(KEYS)]
            for b, bname in BACKBONES:
                if (view, b) not in results:
                    md.append(f"| {bname} | " + " | ".join("-" for _ in KEYS) + " |")
                    continue
                res = results[(view, b)][which]
                cells, vals = [], []
                for k, _ in KEYS:
                    v = np.array([r[k] for r in res], dtype=float)
                    m, s = np.nanmean(v), (np.nanstd(v, ddof=1) if len(v) > 1 else 0.0)
                    cells.append(f"{m:.3f} ± {s:.3f}")
                    vals += [f"{m:.4f}", f"{s:.4f}"]
                md.append(f"| {bname} | " + " | ".join(cells) + " |")
                rows.append([vname, bname] + vals)
            md.append("")
        with open(os.path.join(args.grid, fname), "w", encoding="utf-8") as f:
            f.write("\n".join(md))
        with open(os.path.join(args.grid, fname.replace(".md", ".csv")), "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(rows)
        if which == 1:
            print("\n".join(md))


if __name__ == "__main__":
    main()
