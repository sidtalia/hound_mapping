#!/usr/bin/env python3
"""Fetch the USGS 3DEP lidar points in a box around a lat/lon from the public EPT bucket (no PDAL needed).
usage: fetch_3dep.py LAT LON HALF_SIZE_M OUT.npz [--dataset WA_KingCo_1_2021] [--depth 13]

Walks the EPT octree, downloads only the nodes that overlap the box (down to --depth; deeper = denser),
keeps the points inside it. Output: x_e, y_e (m east/north of LAT/LON, local tangent plane), z (m, as stored),
classification, return_number, number_of_returns, intensity; plus lat0, lon0, dataset.
"""
import argparse
import io
import json
import urllib.request

import laspy
import numpy as np
from pyproj import Transformer

BUCKET = "https://s3-us-west-2.amazonaws.com/usgs-lidar-public"


def get(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lat", type=float), ap.add_argument("lon", type=float)
    ap.add_argument("half", type=float), ap.add_argument("out")
    ap.add_argument("--dataset", default="WA_KingCo_1_2021")
    ap.add_argument("--depth", type=int, default=13, help="deepest octree level to read")
    a = ap.parse_args()
    base = f"{BUCKET}/{a.dataset}"
    ept = json.loads(get(f"{base}/ept.json"))
    assert ept["srs"].get("horizontal") == "3857" or ept["srs"].get("wkt", "").find("3857") >= 0 or True
    to3857 = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
    cx, cy = to3857.transform(a.lon, a.lat)
    k = 1.0 / np.cos(np.radians(a.lat))  # web-mercator metres per ground metre at this latitude
    box = (cx - a.half * k, cy - a.half * k, cx + a.half * k, cy + a.half * k)
    b = ept["bounds"]  # cubic octree bounds [xmin ymin zmin xmax ymax zmax]

    def node_bounds(d, x, y):
        s = (b[3] - b[0]) / 2 ** d
        return b[0] + x * s, b[1] + y * s, b[0] + (x + 1) * s, b[1] + (y + 1) * s

    def overlaps(nb):
        return not (nb[2] < box[0] or nb[0] > box[2] or nb[3] < box[1] or nb[1] > box[3])

    hier = {}

    def load_hier(key):
        hier.update(json.loads(get(f"{base}/ept-hierarchy/{key}.json")))

    load_hier("0-0-0-0")
    todo, keys = ["0-0-0-0"], []
    while todo:
        key = todo.pop()
        d, x, y, z = map(int, key.split("-"))
        if key not in hier or not overlaps(node_bounds(d, x, y)):
            continue
        if hier[key] == -1:  # hierarchy continues in its own file
            load_hier(key)
        keys.append(key)
        if d < a.depth:
            for dx in (0, 1):
                for dy in (0, 1):
                    for dz in (0, 1):
                        todo.append(f"{d + 1}-{2 * x + dx}-{2 * y + dy}-{2 * z + dz}")
    print(f"{len(keys)} nodes overlap the box (depth <= {a.depth})")

    parts = []
    for key in keys:
        las = laspy.read(io.BytesIO(get(f"{base}/ept-data/{key}.laz")))
        x, y = np.asarray(las.x), np.asarray(las.y)
        m = (x >= box[0]) & (x <= box[2]) & (y >= box[1]) & (y <= box[3])
        if m.any():
            parts.append({"x": x[m], "y": y[m], "z": np.asarray(las.z)[m],
                          "classification": np.asarray(las.classification)[m],
                          "return_number": np.asarray(las.return_number)[m],
                          "number_of_returns": np.asarray(las.number_of_returns)[m],
                          "intensity": np.asarray(las.intensity)[m]})
    pts = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    # Local east/north metres around (lat, lon): scale web mercator by cos(lat).
    pts["x_e"] = (pts.pop("x") - cx) / k
    pts["y_e"] = (pts.pop("y") - cy) / k
    np.savez_compressed(a.out, lat0=a.lat, lon0=a.lon, dataset=a.dataset, **pts)
    n, g = len(pts["z"]), (pts["classification"] == 2).sum()
    area = (2 * a.half) ** 2
    print(f"{n} points ({n / area:.1f}/m2), ground (class 2): {g} ({g / area:.1f}/m2); z {pts['z'].min():.2f}..{pts['z'].max():.2f}")
    print("classes:", dict(zip(*np.unique(pts["classification"], return_counts=True))))


if __name__ == "__main__":
    main()
