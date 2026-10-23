"""Spatial structure of the prediction errors of the best model of each mode (Table 2).

For every observation point, the absolute ordinal error e = |predicted class - true class| (0, 1 or 2) of its
out-of-fold prediction in the 10-fold spatial cross-validation (boosted predictions, as in Table 2).

Global Moran's I of e, computed separately for Cagliari, Sassari and Alghero:
  - neighbours: the k nearest points of the same city (k = 8; k = 4 and 16 as sensitivity), distances in metres
    on a local equirectangular projection, row-standardised weights
  - one-sided permutation test for clustering of similar errors (I above its permutation distribution),
    9,999 permutations; Holm adjustment over the three cities of each mode and k
Error map: one compact figure, a row per mode and a column per city, every point coloured by its error (same
colours in all panels, shared legend), on Esri World Gray Canvas tiles (downloaded when the figure is built:
needs internet); sample sizes and error counts in spatial_error_map_caption.txt.

Exploratory, post-hoc analysis (not in the manuscript).

Usage (from the repository root):
    python tools/spatial_errors.py [--grid results/cls_grid] [--no-maps]
Outputs (results/spatial/): spatial_errors_points.csv (per point and mode), spatial_moran.csv,
    spatial_error_map.png/.pdf, spatial_error_map_caption.txt
The maps need contextily (pip install contextily).
"""

import argparse
import csv
import os

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from density_sensitivity import boosted_predictions  # boosts tuned on each fold's validation predictions

GRID = os.path.join("results", "cls_grid")
OUT = os.path.join("results", "spatial")

MODES = [("street", "vgg16", "Street View (VGG16)"), ("aerial", "swin_base", "Aerial (Swin)"),
         ("late", "vgg16", "Late fusion (VGG16)"), ("dual", "swin_base", "Dual encoder (Swin)")]
CITIES = ["Cagliari", "Sassari", "Alghero"]
K_MAIN, KS = 8, (4, 8, 16)
N_PERM, SEED = 9999, 2026
COLOURS = {0: "#fff5f0", 1: "#ef3b2c", 2: "#67000d"}  # one hue, light to dark: no error, one class, two classes
EDGES = {0: "#8c8c8c", 1: "white", 2: "white"}
ATTRIBUTION = "Basemap: Esri World Light Gray Canvas (Esri, HERE, Garmin, © OpenStreetMap contributors, GIS user community)"
LABELS = {0: "0  correct", 1: "1  one class off", 2: "2  two classes off"}


def points():
    with open("folds.csv", newline="", encoding="utf-8") as f:
        return {r["point_id"]: r for r in csv.DictReader(f)}


def errors(grid, view, backbone, pts):
    """[(point_id, city, lon, lat, true class, predicted class, error)] of the run's out-of-fold predictions."""
    out = []
    for i, (t, p) in boosted_predictions(os.path.join(grid, f"{view}_{backbone}_cls3")).items():
        r = pts[i]
        out.append((i, r["city"], float(r["lon"]), float(r["lat"]), t, p, abs(p - t)))
    return out


def metres(lon, lat):
    """Local equirectangular coordinates in metres (city scale: distortion well below 0.1%)."""
    lat0 = np.radians(np.mean(lat))
    return np.c_[np.radians(lon) * 6371008.8 * np.cos(lat0), np.radians(lat) * 6371008.8]


def knn_weights(xy, k):
    """Row-standardised k-nearest-neighbour weights (sparse n x n, self excluded)."""
    _, idx = cKDTree(xy).query(xy, k=k + 1)
    n = len(xy)
    rows = np.repeat(np.arange(n), k)
    return sparse.csr_matrix((np.full(n * k, 1.0 / k), (rows, idx[:, 1:].ravel())), shape=(n, n))


def moran(e, w, rng, n_perm=N_PERM, batch=1000):
    """Global Moran's I with row-standardised weights (S0 = n), its one-sided permutation p-value
    (share of permutations with I >= observed, counting the observed), and the permutation z-score."""
    z = e - e.mean()
    zz = z @ z
    obs = z @ (w @ z) / zz
    perm = []
    for start in range(0, n_perm, batch):
        zp = np.stack([rng.permutation(z) for _ in range(min(batch, n_perm - start))], axis=1)
        perm.append(np.einsum("ij,ij->j", zp, w @ zp) / zz)
    perm = np.concatenate(perm)
    p = (np.sum(perm >= obs) + 1) / (n_perm + 1)
    return obs, p, (obs - perm.mean()) / perm.std(ddof=1)


def holm(p):
    """Holm-adjusted p-values."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def web_mercator(lon, lat):
    r = 6378137.0
    return r * np.radians(lon), r * np.log(np.tan(np.pi / 4 + np.radians(lat) / 2))


def scale_bar(ax, lat, length_m, fontsize=6):
    """Horizontal scale bar of length_m metres (Web Mercator stretches distances by 1 / cos(latitude))."""
    import matplotlib.patheffects as pe
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    length = length_m / np.cos(np.radians(lat))
    x, y = x0 + 0.06 * (x1 - x0), y0 + 0.05 * (y1 - y0)
    ax.plot([x, x + length], [y, y], color="#222222", lw=1.5, solid_capstyle="butt", zorder=10)
    ax.text(x + length / 2, y + 0.02 * (y1 - y0), f"{length_m / 1000:g} km", ha="center", va="bottom",
            fontsize=fontsize, color="#222222", zorder=10,
            path_effects=[pe.withStroke(linewidth=2, foreground="white")])


def error_map(by_mode, path, width_in=7.2):
    """One compact figure: a row per mode, a column per city (same extent and basemap in every row), shared
    legend. Column widths follow each city's shape, so the panels need no padding."""
    import contextily as cx
    import matplotlib
    import xyzservices.providers as xyz
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    source = xyz.Esri.WorldGrayCanvas
    first = next(iter(by_mode.values()))
    extents, tiles = {}, {}
    for city in CITIES:  # the points are the same in every mode: one extent and one basemap per city
        x, y = web_mercator(np.array([r[2] for r in first if r[1] == city]),
                            np.array([r[3] for r in first if r[1] == city]))
        pad = 0.03 * max(np.ptp(x), np.ptp(y))
        extents[city] = (x.min() - pad, x.max() + pad, y.min() - pad, y.max() + pad)
        x0, x1, y0, y1 = extents[city]
        tiles[city] = cx.bounds2img(x0, y0, x1, y1, zoom=14, source=source)
    ratios = [(e[1] - e[0]) / (e[3] - e[2]) for e in (extents[c] for c in CITIES)]
    left, gap, top, bottom = 0.30, 0.03, 0.18, 0.50  # inches: row labels, between panels, city names, legend
    h = (width_in - left - gap * (len(CITIES) - 1) - 0.02) / sum(ratios)
    height_in = top + len(by_mode) * h + gap * (len(by_mode) - 1) + bottom
    fig = plt.figure(figsize=(width_in, height_in))
    titles = {view: title for view, _, title in MODES}
    for r, (view, rows) in enumerate(by_mode.items()):
        x_in = left
        for c, city in enumerate(CITIES):
            w_in = h * ratios[c]
            y_in = height_in - top - (r + 1) * h - r * gap
            ax = fig.add_axes((x_in / width_in, y_in / height_in, w_in / width_in, h / height_in))
            x_in += w_in + gap
            img, ext = tiles[city]
            ax.imshow(img, extent=ext, interpolation="bilinear", zorder=0)
            pts = [p for p in rows if p[1] == city]
            x, y = web_mercator(np.array([p[2] for p in pts]), np.array([p[3] for p in pts]))
            e = np.array([p[6] for p in pts])
            for v in (0, 1, 2):  # rarer, larger errors drawn on top
                m = e == v
                ax.scatter(x[m], y[m], s=1.6 if v == 0 else 2.6, c=COLOURS[v], edgecolors=EDGES[v],
                           linewidths=0.15, zorder=2 + v)
            x0, x1, y0, y1 = extents[city]
            ax.set_xlim(x0, x1)
            ax.set_ylim(y0, y1)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_linewidth(0.4)
            if r == 0:
                ax.set_title(city, fontsize=8, pad=3)
            if c == 0:
                ax.set_ylabel(titles[view].replace(" (", "\n("), fontsize=7, labelpad=3)
            if r == len(by_mode) - 1:
                scale_bar(ax, np.degrees(2 * np.arctan(np.exp((y0 + y1) / 2 / 6378137.0)) - np.pi / 2), 1000)
    handles = [Line2D([], [], marker="o", ls="", color=COLOURS[v], markeredgecolor=EDGES[v], markeredgewidth=0.5,
                      markersize=5, label=LABELS[v]) for v in (0, 1, 2)]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.09 / height_in), ncol=3, frameon=False,
               fontsize=7, handletextpad=0.2, columnspacing=1.5,
               title="Absolute ordinal error |predicted class \u2212 true class|", title_fontsize=7)
    fig.text(1 - 0.02 / width_in, 0.02 / height_in, ATTRIBUTION, ha="right", va="bottom", fontsize=4.5,
             color="#666666")
    for ext in ("png", "pdf"):
        fig.savefig(f"{path}.{ext}", dpi=600 if ext == "png" else None)
    plt.close(fig)


def caption(by_mode, path):
    """Caption text with the sample sizes and the error counts of every panel."""
    n = {c: sum(1 for p in next(iter(by_mode.values())) if p[1] == c) for c in CITIES}
    titles = {view: title for view, _, title in MODES}
    lines = [
        "Absolute ordinal error |predicted class - true class| of the out-of-fold predictions (10-fold spatial "
        "cross-validation, boosted predictions) of the best model of each mode (rows) in "
        + ", ".join(f"{c} (n = {n[c]:,})" for c in CITIES) + " (columns). Each point is one observation point; "
        "0 = correct, 1 = one class off, 2 = two classes off. Scale bars: 1 km. " + ATTRIBUTION + ".",
        "",
        "Error counts 0/1/2 per panel:"]
    for view, rows in by_mode.items():
        cells = []
        for c in CITIES:
            k = np.bincount([p[6] for p in rows if p[1] == c], minlength=3)
            cells.append(f"{c} {k[0]}/{k[1]}/{k[2]}")
        lines.append(f"  {titles[view]}: " + "; ".join(cells))
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", default=GRID)
    ap.add_argument("--no-maps", action="store_true", help="only the Moran's I tables (no tiles needed)")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    pts = points()
    per_point, results, by_mode = [], [], {}
    for m, (view, backbone, title) in enumerate(MODES):
        rows = errors(args.grid, view, backbone, pts)
        per_point += [(view, backbone, *r) for r in rows]
        for k in KS:
            stats = []
            for c, city in enumerate(CITIES):
                cr = [r for r in rows if r[1] == city]
                e = np.array([r[6] for r in cr], dtype=float)
                w = knn_weights(metres(np.array([r[2] for r in cr]), np.array([r[3] for r in cr])), k)
                stats.append((city, len(e), e.mean(), *moran(e, w, np.random.default_rng([SEED, m, c, k]))))
            for (city, n, mean_e, i, p, zs), p_holm in zip(stats, holm([s[4] for s in stats])):
                results.append({"mode": view, "model": backbone, "k": k, "main": k == K_MAIN, "city": city, "n": n,
                                "mean_error": round(mean_e, 4), "moran_i": round(i, 4),
                                "expected_i": round(-1 / (n - 1), 4), "z_perm": round(zs, 2), "p_perm": round(p, 4),
                                "p_holm": round(p_holm, 4)})
        by_mode[view] = rows
    caption(by_mode, os.path.join(OUT, "spatial_error_map_caption.txt"))
    if not args.no_maps:
        error_map(by_mode, os.path.join(OUT, "spatial_error_map"))
    with open(os.path.join(OUT, "spatial_errors_points.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["mode", "model", "point_id", "city", "lon", "lat", "true_class", "predicted_class", "error"])
        w.writerows(per_point)
    with open(os.path.join(OUT, "spatial_moran.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    print(f"Moran's I of the absolute error, k = {K_MAIN} nearest neighbours ({N_PERM} permutations, one-sided, "
          "Holm over the three cities):")
    for r in results:
        if r["main"]:
            print(f"  {r['mode']:7s} {r['city']:9s} I = {r['moran_i']:+.3f} (E = {r['expected_i']:+.4f}, "
                  f"z = {r['z_perm']:+.1f})  p = {r['p_perm']:.4f}  Holm p = {r['p_holm']:.4f}")


if __name__ == "__main__":
    main()
