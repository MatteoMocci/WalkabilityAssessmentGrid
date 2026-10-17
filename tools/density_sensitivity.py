"""Exploratory sensitivity analysis: dual encoder vs Street View-only errors by local building coverage.

1) Points are split into low / medium / high building-coverage groups at the terciles of the observed
   coverage (tools/building_coverage.py: OSM footprints within 100 m).
2) For each backbone, the out-of-fold predictions of the Street View-only and dual-encoder 3-class models
   (class boosts tuned on each fold's validation predictions, as in cls_grid_tables.py) are scored per group:
   macro-F1 and macro-averaged MAE (MAE^M), and the share of points whose absolute error is smaller or larger
   with the dual encoder (paired per point).
   Differences are dual minus Street View; the pooled value is the mean over the six backbones.
3) 95% CIs from a bootstrap over the 1 km spatial blocks of folds.csv (points of a block are resampled
   together, as they are not independent).
This is a post-hoc, exploratory comparison: it describes where aerial imagery helps or hurts, not a causal
effect of density.

Usage:
    python tools/density_sensitivity.py
Outputs (results/density/): density_sensitivity.csv (per group x backbone + pooled, with CIs),
point_errors.csv (per point and backbone), density_groups.csv, figure_density_sensitivity.png/.pdf
"""

import argparse
import csv
import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cls_grid_tables import BACKBONES  # noqa: E402
from cls_thresholds import decide, folds_of, read, tune  # noqa: E402
from metrics_utils import classification_metrics  # noqa: E402

GROUPS = ["Low", "Medium", "High"]
METRICS = [("f1", "Macro-F1"), ("amae", "MAE^M")]


def boosted_predictions(run):
    """{point_id: (label, predicted class)} over all test folds, with the validation-tuned class boosts."""
    out = {}
    for k, d in sorted(folds_of(run).items()):
        vp, vl = read(os.path.join(d, f"fold_{k}_val_preds.csv"))
        tp, tl = read(os.path.join(d, f"fold_{k}_preds.csv"))
        w = tune(vp, vl, "f1", int(np.bincount(vl - 1, minlength=tp.shape[1]).argmax()))
        with open(os.path.join(d, f"fold_{k}_preds.csv"), newline="", encoding="utf-8") as f:
            ids = [r["point_id"] for r in csv.DictReader(f)]
        out.update({i: (int(y), int(p)) for i, y, p in zip(ids, tl, decide(tp, w))})
    return out


def scores(y, p_street, p_dual):
    """Metric values of both models, their difference (dual - street) and the shares of points with a smaller / larger error."""
    s, d = classification_metrics(p_street, y, 3), classification_metrics(p_dual, y, 3)
    out = {}
    for k, _ in METRICS:
        out[f"street_{k}"], out[f"dual_{k}"], out[f"delta_{k}"] = s[k], d[k], d[k] - s[k]
    e = np.abs(p_dual - y) - np.abs(p_street - y)
    out.update(share_dual_better=float((e < 0).mean()),
               share_dual_worse=float((e > 0).mean()))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", default=os.path.join("results", "cls_grid"))
    ap.add_argument("--coverage", default=os.path.join("results", "density", "point_building_coverage.csv"))
    ap.add_argument("--out-dir", default=os.path.join("results", "density"))
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    with open(args.coverage, newline="", encoding="utf-8") as f:
        cov = list(csv.DictReader(f))
    ids = [r["point_id"] for r in cov]
    coverage = np.array([float(r["coverage"]) for r in cov])
    blocks = np.array([r["block"] for r in cov])
    cuts = np.percentile(coverage, [100 / 3, 200 / 3])
    group = np.digitize(coverage, cuts)  # 0 low, 1 medium, 2 high
    with open(os.path.join(args.out_dir, "density_groups.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["group", "coverage_min", "coverage_max", "n_points"])
        for g, name in enumerate(GROUPS):
            v = coverage[group == g]
            w.writerow([name, f"{v.min():.4f}", f"{v.max():.4f}", len(v)])
    print(f"tercile cuts of building coverage: {cuts[0]:.3f}, {cuts[1]:.3f}")

    # per point and backbone: label, Street View and dual predictions (same order as ids)
    preds = {}
    for b, _ in BACKBONES:
        st = boosted_predictions(os.path.join(args.grid, f"street_{b}_cls3"))
        du = boosted_predictions(os.path.join(args.grid, f"dual_{b}_cls3"))
        y = np.array([st[i][0] for i in ids])
        assert all(du[i][0] == st[i][0] for i in ids)
        preds[b] = (y, np.array([st[i][1] for i in ids]), np.array([du[i][1] for i in ids]))
    with open(os.path.join(args.out_dir, "point_errors.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["point_id", "city", "coverage", "group", "backbone", "label", "pred_street", "pred_dual",
                    "abs_error_street", "abs_error_dual"])
        for b, _ in BACKBONES:
            y, ps, pd = preds[b]
            for j, i in enumerate(ids):
                w.writerow([i, cov[j]["city"], f"{coverage[j]:.4f}", GROUPS[group[j]], b, y[j], ps[j], pd[j],
                            abs(ps[j] - y[j]), abs(pd[j] - y[j])])

    def table(idx):
        """{(group, backbone or 'pooled'): scores} on the points idx (with repeats for the bootstrap)."""
        out = {}
        for g, name in enumerate(GROUPS):
            sel = idx[group[idx] == g]
            per = {b: scores(*(a[sel] for a in preds[b])) for b, _ in BACKBONES}
            out.update({(name, b): v for b, v in per.items()})
            out[(name, "pooled")] = {k: float(np.mean([v[k] for v in per.values()])) for k in per[BACKBONES[0][0]]}
        return out

    point_est = table(np.arange(len(ids)))
    # block bootstrap: resample the 1 km blocks with replacement, keep all points of each drawn block
    rng = np.random.default_rng(args.seed)
    uniq = np.unique(blocks)
    members = {u: np.flatnonzero(blocks == u) for u in uniq}
    boot = []
    for _ in range(args.n_boot):
        draw = rng.choice(uniq, size=len(uniq), replace=True)
        boot.append(table(np.concatenate([members[u] for u in draw])))
    keys = [k for k in point_est[(GROUPS[0], "pooled")] if k.startswith("delta_") or k.startswith("share_")]
    rows = []
    for (name, b), est in point_est.items():
        row = {"group": name, "backbone": b, "n_points": int((group == GROUPS.index(name)).sum()), **est}
        for k in keys:
            lo, hi = np.percentile([t[(name, b)][k] for t in boot], [2.5, 97.5])
            row[f"{k}_ci_low"], row[f"{k}_ci_high"] = float(lo), float(hi)
        rows.append(row)
    with open(os.path.join(args.out_dir, "density_sensitivity.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        if r["backbone"] in ("pooled", "swin_base"):
            print(f"{r['group']:6s} {r['backbone']:9s} n={r['n_points']}  dF1={r['delta_f1']:+.3f} "
                  f"[{r['delta_f1_ci_low']:+.3f}, {r['delta_f1_ci_high']:+.3f}]  dMAE^M={r['delta_amae']:+.3f} "
                  f"[{r['delta_amae_ci_low']:+.3f}, {r['delta_amae_ci_high']:+.3f}]  "
                  f"dual better/worse {r['share_dual_better']:.3f}/{r['share_dual_worse']:.3f}")

    # figure: dual - Street View per density group, pooled mean with block-bootstrap CI, backbones as dots
    names = dict(BACKBONES)
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.4))
    for ax, (k, label, better) in zip(axes, [("f1", "Macro-F1", "higher is better"), ("amae", r"MAE$^{M}$", "lower is better")]):
        ax.set_title(f"{label} ({better})", fontsize=10)
        ax.axhline(0, color="0.45", linestyle=(0, (2, 2)), linewidth=1)
        for g, name in enumerate(GROUPS):
            vals = [point_est[(name, b)][f"delta_{k}"] for b, _ in BACKBONES]
            ax.scatter(g + np.linspace(-0.12, 0.12, len(vals)), vals, s=18, color="0.7", edgecolor="0.3",
                       linewidth=0.4, zorder=2, label="One model" if g == 0 else None)
            pooled = [r for r in rows if r["group"] == name and r["backbone"] == "pooled"][0]
            ax.errorbar(g + 0.32, pooled[f"delta_{k}"],
                        yerr=[[pooled[f"delta_{k}"] - pooled[f"delta_{k}_ci_low"]],
                              [pooled[f"delta_{k}_ci_high"] - pooled[f"delta_{k}"]]],
                        fmt="o", color="black", markersize=5, capsize=3, linewidth=1.2, zorder=3,
                        label="Mean of the six models (95% CI)" if g == 0 else None)
        # coverage range of each tercile group (the groups hold the same number of points by construction)
        ax.set_xticks(range(3), [f"{n}\n({100 * coverage[group == g].min():.0f}\u2013{100 * coverage[group == g].max():.0f}%)"
                                 for g, n in enumerate(GROUPS)])
        ax.set_xlim(-0.5, 2.6)
        ax.set_xlabel("Building coverage within 100 m")
        ax.set_ylabel(f"Difference in {label}\n(dual encoder − Street View)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="0.9", linewidth=0.8)
        ax.set_axisbelow(True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(args.out_dir, f"figure_density_sensitivity.{ext}"), dpi=300, bbox_inches="tight")
    print(f"wrote {args.out_dir}/density_sensitivity.csv, point_errors.csv, figure_density_sensitivity.png/.pdf")


if __name__ == "__main__":
    main()
