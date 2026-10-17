"""Local building-coverage ratio of each labelled point from OpenStreetMap building footprints.

coverage = area(union of building footprints within R metres of the point) / area(circle of radius R)

Buildings are downloaded once per city from the Overpass API (ways and multipolygon relations tagged
building=*), cached as raw JSON under views_output/osm_buildings/ with the OSM data timestamp, and
measured in UTM zone 32N (EPSG:32632, metres).

Usage:
    python tools/building_coverage.py                         # radius 100 m
    python tools/building_coverage.py --radius 50 --refresh   # re-download the buildings
Output: results/density/point_building_coverage.csv
"""

import argparse
import csv
import json
import os
import time

import requests
from pyproj import Transformer
import numpy as np
from shapely import STRtree, transform, unary_union
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import polygonize

OVERPASS = "https://overpass-api.de/api/interpreter"
MARGIN_DEG = 0.003  # bbox margin around the points of a city, > 100 m
TO_UTM = Transformer.from_crs("EPSG:4326", "EPSG:32632", always_xy=True).transform


def fetch(city, bbox, path, refresh):
    """Raw Overpass JSON of the buildings in bbox (s, w, n, e), cached at path."""
    if os.path.exists(path) and not refresh:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    s, w, n, e = bbox
    query = (f"[out:json][timeout:300];(way[\"building\"]({s},{w},{n},{e});"
             f"relation[\"building\"][\"type\"=\"multipolygon\"]({s},{w},{n},{e}););out geom;")
    for attempt in range(4):
        r = requests.post(OVERPASS, data={"data": query}, timeout=600,
                          headers={"User-Agent": "perceived-walkability-study/1.0"})
        if r.status_code == 200:
            break
        print(f"  {city}: Overpass HTTP {r.status_code}, retrying in {30 * (attempt + 1)} s")
        time.sleep(30 * (attempt + 1))
    r.raise_for_status()
    data = r.json()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)
    return data


def polygons(data):
    """Building footprints in UTM: closed ways, and multipolygon relations (outer rings minus inner rings)."""
    out = []
    for el in data["elements"]:
        if el["type"] == "way" and len(el.get("geometry", [])) >= 4:
            ring = [(p["lon"], p["lat"]) for p in el["geometry"]]
            if ring[0] == ring[-1]:
                poly = Polygon(ring)
                out.append(poly if poly.is_valid else poly.buffer(0))
        elif el["type"] == "relation":
            lines = {"outer": [], "inner": []}
            for m in el.get("members", []):
                if m["type"] == "way" and m.get("role") in lines and len(m.get("geometry", [])) >= 2:
                    lines[m["role"]].append(LineString([(p["lon"], p["lat"]) for p in m["geometry"]]))
            outer = unary_union(list(polygonize(lines["outer"])))
            if not outer.is_empty:
                inner = unary_union(list(polygonize(lines["inner"])))
                out.append(outer.difference(inner) if not inner.is_empty else outer)
    to_utm = lambda c: np.column_stack(TO_UTM(c[:, 0], c[:, 1]))  # noqa: E731
    return [transform(p, to_utm) for p in out if not p.is_empty]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds-csv", default="folds.csv")
    ap.add_argument("--radius", type=float, default=100.0, help="metres")
    ap.add_argument("--cache-dir", default=os.path.join("views_output", "osm_buildings"))
    ap.add_argument("--out", default=os.path.join("results", "density", "point_building_coverage.csv"))
    ap.add_argument("--refresh", action="store_true", help="download the buildings again")
    args = ap.parse_args()

    with open(args.folds_csv, newline="", encoding="utf-8") as f:
        points = list(csv.DictReader(f))
    rows = []
    for city in sorted({p["city"] for p in points}):
        pts = [p for p in points if p["city"] == city]
        lats, lons = [float(p["lat"]) for p in pts], [float(p["lon"]) for p in pts]
        bbox = (min(lats) - MARGIN_DEG, min(lons) - MARGIN_DEG, max(lats) + MARGIN_DEG, max(lons) + MARGIN_DEG)
        data = fetch(city, bbox, os.path.join(args.cache_dir, f"{city}.json"), args.refresh)
        stamp = data.get("osm3s", {}).get("timestamp_osm_base", "")
        polys = polygons(data)
        tree = STRtree(polys)
        print(f"{city}: {len(polys)} building footprints (OSM data {stamp}), {len(pts)} points")
        for p in pts:
            x, y = TO_UTM(float(p["lon"]), float(p["lat"]))
            circle = Point(x, y).buffer(args.radius, quad_segs=32)
            hits = [polys[i] for i in tree.query(circle, predicate="intersects")]
            built = unary_union(hits).intersection(circle) if hits else None
            rows.append({"point_id": p["point_id"], "city": city, "block": p["block"],
                         "coverage": (built.area / circle.area) if built is not None else 0.0,
                         "n_buildings": len(hits), "radius_m": args.radius, "osm_timestamp": stamp})
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{args.out}: {len(rows)} points")


if __name__ == "__main__":
    main()
