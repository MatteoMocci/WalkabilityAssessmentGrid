"""Spatial structure of the prediction errors of the best model of each mode (Table 2).

For every observation point, the absolute ordinal error e = |predicted class - true class| (0, 1 or 2) of its
out-of-fold prediction in the 10-fold spatial cross-validation (boosted predictions, as in Table 2).

Global Moran's I of e, computed separately for Cagliari, Sassari and Alghero:
  - neighbours: the k nearest points of the same city (k = 8; k = 4 and 16 as sensitivity), distances in metres
    on a local equirectangular projection, row-standardised weights
  - one-sided permutation test for clustering of similar errors (I above its permutation distribution),
    9,999 permutations; Holm adjustment over the 12 tests (4 modes x 3 cities) of each k
Error map: one compact figure, a row per city and a column per mode, every point coloured by its error (same
colours in all panels, shared legend), on an OpenStreetMap basemap without text (streets,
coastline and inland water from Overpass, cached in views_output/osm_basemap/); sample sizes and error counts in spatial_error_map_caption.txt.

Exploratory, post-hoc analysis (not in the manuscript).

Usage (from the repository root):
    python tools/spatial_errors.py [--grid results/cls_grid] [--no-maps]
Outputs (results/spatial/): spatial_summary_table.csv/.tex (macro-F1 and MAE^M per city as mean ± SD over the
    10 test folds, as in Table 2, Moran's I and adjusted p; all from the same predictions; per-fold values in
    spatial_summary_table_folds.csv), spatial_errors_points.csv (per point and mode), spatial_moran.csv,
    spatial_error_map.png/.pdf, spatial_error_map_caption.txt
The map needs shapely and requests (OpenStreetMap download on the first run).
"""

import argparse
import csv
import os

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from density_sensitivity import boosted_predictions  # boosts tuned on each fold's validation predictions
from metrics_utils import classification_metrics  # noqa: E402  (repo root added to sys.path by density_sensitivity)

GRID = os.path.join("results", "cls_grid")
OUT = os.path.join("results", "spatial")

MODES = [("street", "vgg16", "Street View (VGG16)"), ("aerial", "swin_base", "Aerial (Swin)"),
         ("late", "vgg16", "Late fusion (VGG16)"), ("dual", "swin_base", "Dual encoder (Swin)")]
CITIES = ["Cagliari", "Sassari", "Alghero"]
K_MAIN, KS = 8, (4, 8, 16)
N_PERM, SEED = 9999, 2026
COLOURS = {0: "#fff5f0", 1: "#ef3b2c", 2: "#67000d"}  # one hue, light to dark: no error, one class, two classes
EDGES = {0: "#8c8c8c", 1: "white", 2: "white"}
ATTRIBUTION = "Basemap: © OpenStreetMap contributors (ODbL)"
OVERPASS = "https://overpass-api.de/api/interpreter"
OSM_CACHE = os.path.join("views_output", "osm_basemap")
# streets drawn on the basemap (footpaths, service and track roads left out: too dense for small panels)
MAJOR = {"motorway", "trunk", "primary", "secondary", "motorway_link", "trunk_link", "primary_link",
         "secondary_link"}
MINOR = {"tertiary", "tertiary_link", "unclassified", "residential", "living_street", "pedestrian", "road"}
LAND, WATER, ROAD = "#f6f6f4", "#d9e1e7", "#c9c9c9"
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


def fetch_osm(city, bbox, refresh=False):
    """Raw Overpass JSON (cached in views_output/osm_basemap/) of the streets, coastline and inland water in
    bbox (south, west, north, east)."""
    import json
    import time

    import requests
    path = os.path.join(OSM_CACHE, f"{city}.json")
    if os.path.exists(path) and not refresh:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    s_, w_, n_, e_ = bbox
    b = f"({s_},{w_},{n_},{e_})"
    roads = "|".join(sorted(MAJOR | MINOR))
    query = (f"[out:json][timeout:300];(way[\"highway\"~\"^({roads})$\"]{b};way[\"natural\"=\"coastline\"]{b};"
             f"way[\"natural\"=\"water\"]{b};relation[\"natural\"=\"water\"]{b};);out geom;")
    for attempt in range(4):
        r = requests.post(OVERPASS, data={"data": query}, timeout=600,
                          headers={"User-Agent": "perceived-walkability-study/1.0"})
        if r.status_code == 200:
            break
        print(f"  {city}: Overpass HTTP {r.status_code}, retrying in {30 * (attempt + 1)} s")
        time.sleep(30 * (attempt + 1))
    r.raise_for_status()
    data = r.json()
    os.makedirs(OSM_CACHE, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)
    return data


def basemap_layers(data, extent):
    """Web Mercator geometries for one panel: sea and inland water polygons, major and minor street lines.
    The sea is the part of the panel on the right of the coastline (OSM coastlines have the land on the left)."""
    from shapely.geometry import LineString, box
    from shapely.ops import polygonize, unary_union

    def line(geom):
        x, y = web_mercator(np.array([g["lon"] for g in geom]), np.array([g["lat"] for g in geom]))
        return LineString(np.c_[x, y])

    frame = box(extent[0], extent[2], extent[1], extent[3])
    major, minor, coast, water = [], [], [], []
    for el in data["elements"]:
        tags = el.get("tags", {})
        if el["type"] == "way" and len(el.get("geometry", [])) > 1:
            ln = line(el["geometry"])
            if tags.get("natural") == "coastline":
                coast.append(ln)
            elif tags.get("natural") == "water":
                water += list(polygonize([ln]))
            elif tags.get("highway") in MAJOR:
                major.append(ln)
            elif tags.get("highway") in MINOR:
                minor.append(ln)
        elif el["type"] == "relation" and tags.get("natural") == "water":
            outer = [line(m["geometry"]) for m in el.get("members", [])
                     if m.get("role") == "outer" and len(m.get("geometry", [])) > 1]
            water += list(polygonize(unary_union(outer))) if outer else []
    sea = []
    if coast:
        edges = unary_union([*(c.intersection(frame) for c in coast), frame.exterior])
        for face in polygonize(edges):
            pt = face.representative_point()
            c = min(coast, key=lambda ln: ln.distance(pt))
            d = c.project(c.interpolate(c.project(pt)))  # direction of the nearest coastline segment
            a, b = c.interpolate(max(d - 1, 0)), c.interpolate(min(d + 1, c.length))
            if (b.x - a.x) * (pt.y - a.y) - (b.y - a.y) * (pt.x - a.x) < 0:  # right of the coastline: sea
                sea.append(face)
    clip = lambda gs: [g.intersection(frame) for g in gs if g.intersects(frame)]  # noqa: E731
    return clip(sea), clip(water), clip(major), clip(minor)


def draw_basemap(ax, layers):
    from matplotlib.collections import LineCollection, PatchCollection
    from matplotlib.patches import Polygon as MplPolygon
    sea, water, major, minor = layers
    ax.set_facecolor(LAND)

    def parts(g):
        return list(g.geoms) if hasattr(g, "geoms") else [g]
    polys = [MplPolygon(np.asarray(p.exterior.coords)) for g in sea + water for p in parts(g)
             if p.geom_type == "Polygon" and not p.is_empty]
    ax.add_collection(PatchCollection(polys, facecolor=WATER, edgecolor="none", zorder=0.1, rasterized=True))
    for lines, lw in ((minor, 0.25), (major, 0.6)):
        segs = [np.asarray(ln.coords) for g in lines for ln in parts(g)
                if ln.geom_type == "LineString" and not ln.is_empty]
        ax.add_collection(LineCollection(segs, colors=ROAD, linewidths=lw, zorder=0.2, rasterized=True))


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
    """One compact figure: a row per city, a column per mode (same extent and basemap in every column), shared
    legend. Row heights follow each city's shape, so the panels need no padding."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    first = next(iter(by_mode.values()))
    extents, layers = {}, {}
    for city in CITIES:  # the points are the same in every mode: one extent and one basemap per city
        x, y = web_mercator(np.array([r[2] for r in first if r[1] == city]),
                            np.array([r[3] for r in first if r[1] == city]))
        pad = 0.03 * max(np.ptp(x), np.ptp(y))
        extents[city] = (x.min() - pad, x.max() + pad, y.min() - pad, y.max() + pad)
        lon = np.array([r[2] for r in first if r[1] == city])
        lat = np.array([r[3] for r in first if r[1] == city])
        margin = 0.15 * max(np.ptp(lon), np.ptp(lat))  # larger than the panel, so the coastline reaches its edges
        data = fetch_osm(city, (lat.min() - margin, lon.min() - margin, lat.max() + margin, lon.max() + margin))
        layers[city] = basemap_layers(data, extents[city])
    ratios = {c: (e[1] - e[0]) / (e[3] - e[2]) for c, e in extents.items()}  # width / height of each city
    left, gap, top, bottom = 0.18, 0.03, 0.18, 0.50  # inches: city names, between panels, mode names, legend
    w = (width_in - left - gap * (len(by_mode) - 1) - 0.02) / len(by_mode)
    height_in = top + sum(w / ratios[c] for c in CITIES) + gap * (len(CITIES) - 1) + bottom
    fig = plt.figure(figsize=(width_in, height_in))
    titles = {view: title for view, _, title in MODES}
    y_top = height_in - top
    for r, city in enumerate(CITIES):
        h = w / ratios[city]
        y_in = y_top - h
        y_top = y_in - gap
        for c, (view, rows) in enumerate(by_mode.items()):
            x_in = left + c * (w + gap)
            ax = fig.add_axes((x_in / width_in, y_in / height_in, w / width_in, h / height_in))
            draw_basemap(ax, layers[city])
            pts = [p for p in rows if p[1] == city]
            x, y = web_mercator(np.array([p[2] for p in pts]), np.array([p[3] for p in pts]))
            e = np.array([p[6] for p in pts])
            for v in (0, 1, 2):  # rarer, larger errors drawn on top
                m = e == v
                ax.scatter(x[m], y[m], s=1.2 if v == 0 else 2.0, c=COLOURS[v], edgecolors=EDGES[v],
                           linewidths=0.12, zorder=2 + v)
            x0, x1, y0, y1 = extents[city]
            ax.set_xlim(x0, x1)
            ax.set_ylim(y0, y1)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_linewidth(0.4)
            if r == 0:
                ax.set_title(titles[view], fontsize=7, pad=3)
            if c == 0:
                ax.set_ylabel(city, fontsize=8, labelpad=3)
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


def summary_table(by_mode, results, fold, path):
    """Predictive performance and spatial autocorrelation per city and configuration, from the same out-of-fold
    predictions. Macro-F1 and MAE^M as in Table 2 (classification_metrics, boosted predictions): computed on each
    city's points within each test fold, then mean and SD (ddof = 1) over the 10 folds. Moran's I of the absolute
    error with k = K_MAIN and its Holm-adjusted p (12 tests). Writes <path>.csv, <path>.tex and the per-fold
    values to <path>_folds.csv."""
    titles = {"street": "Street View", "aerial": "Aerial", "late": "Late fusion", "dual": "Dual encoder"}
    moran_main = {(r["mode"], r["city"]): r for r in results if r["k"] == K_MAIN}
    rows, per_fold = [], []
    for city in CITIES:
        for view, pts in by_mode.items():
            scores = []
            for k in sorted({fold[p[0]] for p in pts}):
                cp = [p for p in pts if p[1] == city and fold[p[0]] == k]
                met = classification_metrics(np.array([p[5] for p in cp]), np.array([p[4] for p in cp]), 3)
                scores.append((met["f1"], met["amae"]))
                per_fold.append({"city": city, "configuration": titles[view], "fold": k, "n": len(cp),
                                 "macro_f1": round(met["f1"], 4), "mae_m": round(met["amae"], 4)})
            f1, amae = np.array(scores).T
            m = moran_main[(view, city)]
            rows.append({"city": city, "configuration": titles[view], "model": m["model"], "n_folds": len(f1),
                         "macro_f1_mean": round(f1.mean(), 4), "macro_f1_sd": round(f1.std(ddof=1), 4),
                         "mae_m_mean": round(amae.mean(), 4), "mae_m_sd": round(amae.std(ddof=1), 4),
                         "moran_i": m["moran_i"], "p_holm": m["p_holm"]})
    for name, data in ((f"{path}.csv", rows), (f"{path}_folds.csv", per_fold)):
        with open(name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    p_fmt = lambda p: "<.001" if p < 0.001 else f"{p:.4f}".lstrip("0")  # noqa: E731
    body = []
    for i, r in enumerate(rows):
        city = rf"\multirow{{4}}{{*}}{{{r['city']}}}" if i % 4 == 0 else ""
        body.append(f"{city} & {r['configuration']} & {r['macro_f1_mean']:.4f} $\\pm$ {r['macro_f1_sd']:.4f} & "
                    f"{r['mae_m_mean']:.4f} $\\pm$ {r['mae_m_sd']:.4f} & "
                    + f"{r['moran_i']:.4f}".replace("-", "$-$") + f" & {p_fmt(r['p_holm'])} \\\\")
        if i % 4 == 3 and i < len(rows) - 1:
            body.append(r"\midrule")
    tex = "\n".join([
        r"\begin{table}", r"\centering",
        r"\caption{Predictive performance and spatial autocorrelation of the errors of the best model of each "
        r"configuration, per city. Macro-F1 and MAE$^{M}$: mean $\pm$ standard deviation over the 10 spatial test "
        r"folds of the values computed on the city's points in each fold (as in Table 2). Moran's $I$ of the "
        rf"absolute ordinal error of the same out-of-fold predictions, {K_MAIN} nearest neighbours "
        rf"(row-standardised), one-sided permutation test ({N_PERM:,} permutations), $p$ Holm-adjusted over the "
        r"12 configuration $\times$ city tests.}", r"\label{tab:spatial_errors}",
        r"\begin{tabular}{llcccc}", r"\toprule",
        r"City & Configuration & Macro-F1 & MAE$^{M}$ & Moran's $I$ & Adjusted $p$ \\", r"\midrule",
        *body, r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    with open(f"{path}.tex", "w", encoding="utf-8") as f:
        f.write(tex)
    return rows


def caption(by_mode, path):
    """Caption text with the sample sizes and the error counts of every panel."""
    n = {c: sum(1 for p in next(iter(by_mode.values())) if p[1] == c) for c in CITIES}
    titles = {view: title for view, _, title in MODES}
    lines = [
        "Absolute ordinal error |predicted class - true class| of the out-of-fold predictions (10-fold spatial "
        "cross-validation, boosted predictions) of the best model of each mode (columns) in "
        + ", ".join(f"{c} (n = {n[c]:,})" for c in CITIES) + " (rows). Each point is one observation point; "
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
            for c, city in enumerate(CITIES):
                cr = [r for r in rows if r[1] == city]
                e = np.array([r[6] for r in cr], dtype=float)
                w = knn_weights(metres(np.array([r[2] for r in cr]), np.array([r[3] for r in cr])), k)
                i, p, zs = moran(e, w, np.random.default_rng([SEED, m, c, k]))
                n = len(e)
                results.append({"mode": view, "model": backbone, "k": k, "main": k == K_MAIN, "city": city, "n": n,
                                "mean_error": round(e.mean(), 4), "moran_i": round(i, 4),
                                "expected_i": round(-1 / (n - 1), 4), "z_perm": round(zs, 2), "p_perm": p,
                                "p_holm": None,
                                "weights": f"{k} nearest neighbours, row-standardised (each 1/{k})",
                                "n_permutations": N_PERM, "alternative": "greater (clustering of similar errors)",
                                "p_definition": "(1 + #permuted I >= observed I) / (1 + n_permutations)",
                                "holm_family": f"all {len(MODES) * len(CITIES)} tests (4 modes x 3 cities) with k = {k}",
                                "seed": SEED})
        by_mode[view] = rows
    for k in KS:  # Holm over the 12 tests (4 modes x 3 cities) of each neighbourhood size
        family = [r for r in results if r["k"] == k]
        for r, adj in zip(family, holm([r["p_perm"] for r in family])):
            r["p_holm"] = round(adj, 4)
    for r in results:
        r["p_perm"] = round(r["p_perm"], 4)
    table = summary_table(by_mode, results, {i: int(r["fold"]) for i, r in pts.items()},
                          os.path.join(OUT, "spatial_summary_table"))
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
    print(f"{'City':9s} {'Configuration':13s} {'Macro-F1 (mean ± SD)':>20s} {'MAE^M (mean ± SD)':>18s} "
          f"{'Moran I':>8s} {'Adj. p':>7s}")
    for r in table:
        print(f"{r['city']:9s} {r['configuration']:13s} {r['macro_f1_mean']:11.4f} ± {r['macro_f1_sd']:.4f} "
              f"{r['mae_m_mean']:9.4f} ± {r['mae_m_sd']:.4f} {r['moran_i']:+8.4f} {r['p_holm']:7.4f}")
    print()
    print(f"Moran's I of the absolute error, k = {K_MAIN} nearest neighbours ({N_PERM} permutations, one-sided, "
          "Holm over the 12 mode x city tests):")
    for r in results:
        if r["main"]:
            print(f"  {r['mode']:7s} {r['city']:9s} I = {r['moran_i']:+.3f} (E = {r['expected_i']:+.4f}, "
                  f"z = {r['z_perm']:+.1f})  p = {r['p_perm']:.4f}  Holm p = {r['p_holm']:.4f}")


if __name__ == "__main__":
    main()
