#!/usr/bin/env python3
"""Surface material map (paved / grass / structure) at 10 cm from lidar intensity, OSM and the structure layer.
usage: material_map.py BAG_DIR SIGNALS.npz ALIGN.json OSM.json STRUCT_MAP.npz OUT.npz [--thr 30] [--cell 0.10]

Lidar: ground returns 1.5-8 m from the robot (height within 0.15 m of the ground plane under base_link, which is
0.42 m above the ground), moved to the world frame with the EKF pose and ALIGN; median intensity per cell.
Livox intensity on this bag: OSM grass median 69 (p25 44), OSM paving median 15 (p75 18); a cell with >= 5 returns
is grass if its median intensity >= --thr, else paved.
Cells without enough returns: OSM (inside a landuse=grass polygon -> grass; within 1.5 m of a paved highway -> paved),
then the nearest labelled cell. Structure cells (struct > 0.3 m in STRUCT_MAP) -> structure. 3x3 majority filter.
Output: E, N (cell centres), label (0 paved, 1 grass, 2 structure), source (0 lidar, 1 OSM, 2 nearest), names.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.path import Path as MPath
from rosbags.highlevel import AnyReader
from scipy import ndimage
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

PAVED, GRASS, STRUCT = 0, 1, 2
ap = argparse.ArgumentParser()
for k in ("bag", "signals", "align", "osm", "struct", "out"):
    ap.add_argument(k)
ap.add_argument("--thr", type=float, default=30.0)
ap.add_argument("--cell", type=float, default=0.10)
ap.add_argument("--min-returns", type=int, default=5)
a = ap.parse_args()
S, A, O, M = np.load(a.signals), json.load(open(a.align)), json.load(open(a.osm)), np.load(a.struct)
th = np.radians(A["yaw_deg"])
R2 = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
E = np.arange(M["E"][0], M["E"][-1], a.cell) + a.cell / 2
N = np.arange(M["N"][0], M["N"][-1], a.cell) + a.cell / 2
ne, nn = len(E), len(N)

# ---- lidar intensity per cell
te, pe, qe = S["ekf/t"], S["ekf/pos"], S["ekf/quat"]
sl = Slerp(te, Rotation.from_quat(qe[:, [1, 2, 3, 0]]))
T_bl, keys, vals = None, [], []
with AnyReader([Path(a.bag)]) as r:
    cons = [c for c in r.connections if c.topic in ("/livox/cloud", "/tf_static")]
    for c, _, raw in r.messages(connections=cons):
        m = r.deserialize(raw, c.msgtype)
        if c.topic == "/tf_static":
            for tr in m.transforms:
                if tr.header.frame_id == "base_link" and tr.child_frame_id == "livox_frame":
                    tt, rr = tr.transform.translation, tr.transform.rotation
                    T_bl = np.eye(4)
                    T_bl[:3, :3] = Rotation.from_quat([rr.x, rr.y, rr.z, rr.w]).as_matrix()
                    T_bl[:3, 3] = [tt.x, tt.y, tt.z]
            continue
        if T_bl is None:
            continue
        t = m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec
        if t < te[0] or t > te[-1]:
            continue
        f = {x.name: x.offset for x in m.fields}
        buf = np.frombuffer(m.data, np.uint8).reshape(-1, m.point_step)
        col = lambda n: np.ascontiguousarray(buf[:, f[n]:f[n] + 4]).view("<f4")[:, 0]
        p = np.stack([col("x"), col("y"), col("z")], 1).astype(np.float64)
        inten = col("intensity")
        rng = np.linalg.norm(p, axis=1)
        pb = p @ T_bl[:3, :3].T + T_bl[:3, 3]
        ok = (rng > 1.5) & (rng < 8.0) & (np.abs(pb[:, 2] + 0.42) < 0.15)
        if not ok.any():
            continue
        T = np.eye(4)
        T[:3, :3] = sl([t]).as_matrix()[0]
        T[:3, 3] = [np.interp(t, te, pe[:, i]) for i in range(3)]
        w = pb[ok] @ T[:3, :3].T + T[:3, 3]
        en = w[:, :2] @ R2.T + A["origin_en"]
        i = np.floor((en[:, 1] - N[0] + a.cell / 2) / a.cell).astype(int)
        j = np.floor((en[:, 0] - E[0] + a.cell / 2) / a.cell).astype(int)
        good = (i >= 0) & (i < nn) & (j >= 0) & (j < ne)
        keys.append(i[good] * ne + j[good])
        vals.append(inten[ok][good])
keys, vals = np.concatenate(keys), np.concatenate(vals)
order = np.argsort(keys, kind="stable")
keys, vals = keys[order], vals[order]
starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
ends = np.r_[starts[1:], len(keys)]
cnt = ends - starts
med = np.array([np.median(vals[s:e]) for s, e in zip(starts, ends)])
label = np.full(nn * ne, -1, int)
source = np.full(nn * ne, -1, int)
enough = cnt >= a.min_returns
label[keys[starts][enough]] = np.where(med[enough] >= a.thr, GRASS, PAVED)
source[keys[starts][enough]] = 0
label, source = label.reshape(nn, ne), source.reshape(nn, ne)
print(f"lidar: {len(vals)} ground returns, {enough.sum()} cells with >= {a.min_returns}; grass {np.mean(label[source == 0] == GRASS):.2f} of them")

# ---- OSM where the lidar has nothing
lat0, lon0, Re = A["ref_lat"], A["ref_lon"], 6378137.0
to_en = lambda lat, lon: ((lon - lon0) * np.pi / 180 * Re * np.cos(np.radians(lat0)), (lat - lat0) * np.pi / 180 * Re)
GX, GY = np.meshgrid(E, N)
pts = np.stack([GX.ravel(), GY.ravel()], 1)
osm_grass = np.zeros(len(pts), bool)
segs = []
for el in O["elements"]:
    tg = el.get("tags", {})
    if "geometry" not in el:
        continue
    xy = np.array([to_en(g["lat"], g["lon"]) for g in el["geometry"]])
    if tg.get("landuse") == "grass":
        osm_grass |= MPath(xy).contains_points(pts)
    if "highway" in tg and tg.get("surface") in ("asphalt", "concrete", "paving_stones", "paved"):
        segs.append(np.concatenate([np.linspace(p, q, max(2, int(np.linalg.norm(q - p) / 0.2))) for p, q in zip(xy[:-1], xy[1:])]))
d_paved, _ = cKDTree(np.concatenate(segs)).query(pts)
osm = np.full(len(pts), -1)
osm[osm_grass] = GRASS
osm[d_paved < 1.5] = PAVED
osm = osm.reshape(nn, ne)
fill = (label < 0) & (osm >= 0)
label[fill], source[fill] = osm[fill], 1
# agreement of lidar and OSM where both exist
both = (source == 0) & (osm >= 0)
print(f"lidar vs OSM where both: agree {np.mean(label[both] == osm[both]):.3f} on {both.sum()} cells "
      f"(OSM grass called paved {np.mean(label[both & (osm == GRASS)] == PAVED):.3f}, OSM paved called grass {np.mean(label[both & (osm == PAVED)] == GRASS):.3f})")
# nearest labelled cell for the rest
miss = label < 0
_, idx = ndimage.distance_transform_edt(miss, return_distances=True, return_indices=True)
label[miss] = label[idx[0][miss], idx[1][miss]]
source[miss] = 2
# majority filter (paved vs grass), then structures on top
grass_frac = ndimage.uniform_filter((label == GRASS).astype(float), size=3)
label = np.where(grass_frac > 0.5, GRASS, PAVED)
st = RegularGridInterpolator((M["N"], M["E"]), M["struct"], bounds_error=False, fill_value=0.0)(np.stack([GY.ravel(), GX.ravel()], 1)).reshape(nn, ne)
label[st > 0.3] = STRUCT
np.savez_compressed(a.out, E=E, N=N, label=label.astype(np.int8), source=source.astype(np.int8), names=np.array(["paved", "grass", "structure"]),
                    thr=a.thr, align=json.dumps(A))
print(f"map {nn}x{ne} at {a.cell} m: paved {np.mean(label == PAVED):.2f}, grass {np.mean(label == GRASS):.2f}, structure {np.mean(label == STRUCT):.2f}; "
      f"source lidar {np.mean(source == 0):.2f}, OSM {np.mean(source == 1):.2f}, nearest {np.mean(source == 2):.2f}")
