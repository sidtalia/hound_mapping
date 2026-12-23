#!/usr/bin/env python3
"""Add buildings, walls, railings and other fixed structures to the GP ground map.
usage: structures.py GROUND_MAP.npz OSM.json DEP.npz BAG_LIDAR.npz GROUND.npz SIGNALS.npz OUT.npz [--carve 0.45]

Buildings: OSM building footprints, raised to the median 3DEP non-ground height inside the footprint (roof).
Low structures: the bag's lidar voxels (aggregate_lidar.py), moved to the world frame with the alignment, the odom tilt
plane and the height drift. A 10 cm cell is a structure when it has returns from near the ground (0.12-0.5 m above it)
up: walls, railings, posts, trunks, hedges. Its top = the 95th percentile of the returns below MAX_LOW m, and it must
reach MIN_TOP m (lower tops are grass). Cells with
returns only high up (tree canopy, the arcade roof) are not structures: the ground continues under them.
Carve: cells within --carve m of the driven path stay ground (the car drove there).
Output: the map format of gp_terrain.py with z = max(ground, structure top), plus ground, struct (top above ground).
"""
import argparse
import json

import numpy as np
from matplotlib.path import Path as MPath
from scipy import ndimage
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree

MAX_LOW = 2.5
MIN_TOP = 0.4  # m: lower tops are grass / vegetation the car drives over (lawn grass here is < 0.3 m)
ap = argparse.ArgumentParser()
for k in ("map", "osm", "dep", "lidar", "ground", "signals", "out"):
    ap.add_argument(k)
ap.add_argument("--carve", type=float, default=0.45)
ap.add_argument("--no-low", action="store_true", help="buildings only (physics: bush foliage over the path edge is not rigid)")
a = ap.parse_args()
M, O, D, B, G, S = (np.load(a.map), json.load(open(a.osm)), np.load(a.dep), np.load(a.lidar), np.load(a.ground), np.load(a.signals))
A = json.loads(str(M["align"]))
E, N, Zg = M["E"], M["N"], M["z"].astype(np.float64)
res = float(E[1] - E[0])
GX, GY = np.meshgrid(E, N)
ground_at = RegularGridInterpolator((N, E), Zg, bounds_error=False, fill_value=np.nan)
lat0, lon0, Re = A["ref_lat"], A["ref_lon"], 6378137.0
to_en = lambda lat, lon: ((lon - lon0) * np.pi / 180 * Re * np.cos(np.radians(lat0)), (lat - lat0) * np.pi / 180 * Re)
struct = np.zeros_like(Zg)

# ---- buildings: OSM footprint x 3DEP roof height (3DEP datum shifted onto the map datum like gp_terrain.py)
nong = (D["classification"] == 1)
dep_xy = np.stack([D["x_e"][nong], D["y_e"][nong]], 1)
dep_z = D["z"][nong] - float(M["datum_shift"])
pts = np.stack([GX.ravel(), GY.ravel()], 1)
for el in O["elements"]:
    if "building" not in el.get("tags", {}) or el["type"] != "way":
        continue
    poly = np.array([to_en(g["lat"], g["lon"]) for g in el["geometry"]])
    path = MPath(poly)
    inside_dep = path.contains_points(dep_xy)
    if inside_dep.sum() < 20:
        continue
    roof = float(np.median(dep_z[inside_dep]))
    inside = path.contains_points(pts).reshape(Zg.shape)
    struct[inside] = np.maximum(struct[inside], roof - Zg[inside])
    print(f"building {el['tags'].get('name', el['id'])}: {inside.sum() * res * res:.0f} m2 in the map, roof {roof - np.median(Zg[inside]) if inside.any() else 0:.1f} m above ground")

# ---- low structures from the bag lidar (world frame)
th = np.radians(A["yaw_deg"])
R2 = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
xyz = B["xyz"].astype(np.float64)
en = xyz[:, :2] @ R2.T + A["origin_en"]
pl = G["plane"]
t_scan = G["scan_t"][0] + B["first_scan"] / 9.9  # approximate time of the voxel's first hit
zw = xyz[:, 2] + float(G["z0"]) + pl[0] + en @ pl[1:] + np.interp(t_scan, G["scan_t"], G["b_smooth"])
hag = zw - ground_at(en[:, ::-1])
ok = np.isfinite(hag) & (B["count"] >= 2)
cell = 0.10
ij = np.floor(en[ok] / cell).astype(np.int64)
key = ij[:, 0] * 1_000_000 + ij[:, 1]
h = hag[ok]
low = (h > 0.12) & (h < 0.5)
order = np.argsort(key, kind="stable")
key, h, low, ij = key[order], h[order], low[order], ij[order]
starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
ends = np.r_[starts[1:], len(key)]
cells, tops = [], []
for s0, e0 in zip(starts, ends):
    hh = h[s0:e0]
    if low[s0:e0].sum() >= 2 and (hh > 0.12).sum() >= 4:
        sel = hh[(hh > 0.12) & (hh < MAX_LOW)]
        if len(sel) and np.percentile(sel, 95) >= MIN_TOP:
            cells.append((ij[s0] + 0.5) * cell)
            tops.append(np.percentile(sel, 95))
cells, tops = np.array(cells), np.array(tops)
print(f"low structures: {len(cells)} cells of {cell} m from the bag lidar, top median {np.median(tops):.2f} m, p95 {np.percentile(tops, 95):.2f} m")
ci = np.clip(((cells[:, 1] - N[0]) / res).round().astype(int), 0, len(N) - 1)
cj = np.clip(((cells[:, 0] - E[0]) / res).round().astype(int), 0, len(E) - 1)
low_img = np.zeros_like(Zg)
np.maximum.at(low_img, (ci, cj), tops)
low_img = ndimage.grey_dilation(low_img, size=(3, 3))  # 10 cm cells onto the 5 cm grid
low_img = ndimage.median_filter(low_img, size=3)       # drop isolated cells (moving people, noise)
if not a.no_low:
    struct = np.maximum(struct, low_img)

# ---- carve the driven corridor
path_en = M["path_en"]
d, _ = cKDTree(path_en).query(pts)
carve = (d < a.carve).reshape(Zg.shape)
print(f"carved {np.count_nonzero(carve & (struct > 0)) * res * res:.1f} m2 of structure along the driven path")
struct[carve] = 0.0
out = {k: M[k] for k in M.files}
out["ground"] = Zg.astype(np.float32)
out["struct"] = struct.astype(np.float32)
out["z"] = (Zg + struct).astype(np.float32)
np.savez_compressed(a.out, **out)
print(f"structures cover {np.count_nonzero(struct > 0.05) * res * res:.0f} m2 of {Zg.size * res * res:.0f} m2")
