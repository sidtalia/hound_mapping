#!/usr/bin/env python3
"""Split the structure layer into what blocks the car (rigid / vegetation) and what is overhead (canopy, arcade roof).
usage: structure_class.py MAP.npz FEATURES.npz YOLOE_COLMAX.npz OSM.json OUT.npz [--band 0.30,0.80] [--min-band 3]
                          [--veg-tree 0.6] [--veg-sca 0.45] [--veg-width 0.35] [--person 0.3] [--carve 0.45]

MAP: structures.py output (ground, struct, path_en, align). FEATURES: structure_features.py output (band voxels, world
frame). YOLOE_COLMAX: per world cell mean of the dora feature_map column_max channels (tree, wall, person, ...).
Footprint (blocks the car): 10 cm cells with >= --min-band voxels in the --band height range above the ground (above
lawn grass, up to about the car's height), 3x3 median filtered, outside OSM buildings, not within --carve m of the path.
Structure-layer cells (struct > 0.3 m, not a building) outside the footprint are OVERHEAD: tree canopy, roofs; the
ground continues under them.
Footprint cells, from the band voxels in the cell's 3x3 neighbourhood (0.15 m) and YOLOE at the cell:
  TRANSIENT   YOLOE person >= --person (people, possibly with what they sit on)
  VEGETATION  YOLOE tree share tree / (tree + wall) >= --veg-tree (YOLOE saw the cell), and the large-scale scattering
              median >= --veg-sca (foliage), and local width >= --veg-width m (trunks and posts are thinner)
  RIGID       everything else, including cells YOLOE never saw (the safe default: walls, pillars, railings, steps,
              trunks, benches)
then a 5x5 majority filter inside the footprint.
Output: E, N (map grid), cls (0 ground, 1 building, 2 rigid, 3 vegetation, 4 overhead, 5 transient), names, colors,
per-cell features (tree_share, sca2, width, person), and per voxel of FEATURES: label (class of its cell, -1 none).
"""
import argparse
import json

import numpy as np
from matplotlib.path import Path as MPath
from scipy import ndimage
from scipy.spatial import cKDTree

NAMES = ["ground", "building", "rigid", "vegetation", "overhead", "transient"]
COLORS = np.array([[0.5, 0.5, 0.5], [0.55, 0.35, 0.25], [1.0, 0.15, 0.15], [0.15, 0.9, 0.15], [0.3, 0.7, 1.0], [1.0, 0.3, 1.0]])
ap = argparse.ArgumentParser()
for k in ("map", "features", "yoloe", "osm", "out"):
    ap.add_argument(k)
ap.add_argument("--band", default="0.30,0.80")
ap.add_argument("--min-band", type=int, default=3)
ap.add_argument("--veg-tree", type=float, default=0.6)
ap.add_argument("--veg-sca", type=float, default=0.45)
ap.add_argument("--veg-width", type=float, default=0.35)
ap.add_argument("--person", type=float, default=0.3)
ap.add_argument("--carve", type=float, default=0.45)
a = ap.parse_args()
M, F, Y, O = np.load(a.map), np.load(a.features), np.load(a.yoloe), json.load(open(a.osm))
A = json.loads(str(M["align"]))
E, N = M["E"], M["N"]
res = float(E[1] - E[0])
lo, hi = map(float, a.band.split(","))
GE, GN = np.meshgrid(E, N)
pts = np.stack([GE.ravel(), GN.ravel()], 1)

# ---- buildings (OSM) and carve
lat0, lon0, Re = A["ref_lat"], A["ref_lon"], 6378137.0
to_en = lambda lat, lon: ((lon - lon0) * np.pi / 180 * Re * np.cos(np.radians(lat0)), (lat - lat0) * np.pi / 180 * Re)
bld = np.zeros(len(pts), bool)
for el in O["elements"]:
    if "building" in el.get("tags", {}) and el["type"] == "way":
        bld |= MPath(np.array([to_en(g["lat"], g["lon"]) for g in el["geometry"]])).contains_points(pts)
bld = bld.reshape(GE.shape) & (M["struct"] > 0.3)
d_path, _ = cKDTree(M["path_en"]).query(pts)
carve = (d_path < a.carve).reshape(GE.shape)

# ---- footprint: band voxels per cell (10 cm counting cells onto the map grid)
hag = F["hag"]
inband = (hag >= lo) & (hag <= hi)
vi = np.clip(np.round((F["en"][:, 1] - N[0]) / res).astype(int), 0, len(N) - 1)
vj = np.clip(np.round((F["en"][:, 0] - E[0]) / res).astype(int), 0, len(E) - 1)
cnt = np.zeros(GE.shape)
np.add.at(cnt, (vi[inband], vj[inband]), 1)
cnt10 = ndimage.uniform_filter(cnt, size=2) * 4  # ~10 cm cells
foot = ndimage.median_filter(cnt10 >= a.min_band, size=3) & ~bld & ~carve
low = (M["struct"] > 0.3) & ~bld & ~carve
overhead = low & ~ndimage.binary_dilation(foot, iterations=2)

# ---- per footprint cell features
ch = [str(x) for x in Y["channels"]]
ym = Y["mean"].astype(np.float32)
tree = ndimage.uniform_filter(np.nan_to_num(ym[ch.index("tree")]), size=3)
wall = ndimage.uniform_filter(np.nan_to_num(ym[ch.index("wall")]), size=3)
person = ndimage.maximum_filter(np.nan_to_num(ym[ch.index("person")]), size=3)
seen = (tree + wall) > 0.03
tree_share = np.where(seen, tree / (tree + wall + 1e-6), np.nan)
dt = ndimage.distance_transform_edt(foot) * res
width = 2 * ndimage.maximum_filter(dt, size=int(round(0.3 / res)) | 1)
# large-scale scattering: mean of the band voxels in the cell's 3x3 neighbourhood (0.15 m)
s_sum = np.zeros(GE.shape)
np.add.at(s_sum, (vi[inband], vj[inband]), F["sca2"][inband])
k3 = np.ones((3, 3))
c3 = ndimage.convolve(cnt, k3, mode="constant")
sca2 = np.where(foot & (c3 > 0), ndimage.convolve(s_sum, k3, mode="constant") / np.maximum(c3, 1), np.nan)

veg = foot & seen & (tree_share >= a.veg_tree) & (np.nan_to_num(sca2) >= a.veg_sca) & (width >= a.veg_width)
trans = foot & (person >= a.person)
cls = np.zeros(GE.shape, np.int8)
cls[bld] = 1
cls[foot] = 2
cls[veg] = 3
cls[trans] = 5
# 5x5 majority among footprint classes (rigid / vegetation / transient)
votes = np.stack([ndimage.uniform_filter((cls == k).astype(float), size=5) for k in (2, 3, 5)])
cls[foot] = np.array([2, 3, 5])[np.argmax(votes[:, foot], 0)]
cls[overhead] = 4

# ---- per voxel label (class of its cell; voxels above the band over the footprint take the footprint class)
label = cls[vi, vj].astype(int)
label[label == 0] = -1
area = lambda m: m.sum() * res * res
print(f"footprint {area(foot):.0f} m2: rigid {area(cls == 2):.0f}, vegetation {area(cls == 3):.0f}, transient {area(cls == 5):.0f}; "
      f"overhead {area(cls == 4):.0f} m2; buildings {area(cls == 1):.0f} m2 (structure layer without buildings: {area(low):.0f} m2)")
print(f"footprint cells YOLOE saw: {np.mean(seen[foot]):.2f}")
np.savez_compressed(a.out, E=E, N=N, cls=cls, names=np.array(NAMES), colors=COLORS, tree_share=tree_share.astype(np.float32),
                    sca2=sca2.astype(np.float32), width=width.astype(np.float32), person=person.astype(np.float32),
                    label=label, args=json.dumps(vars(a)))
