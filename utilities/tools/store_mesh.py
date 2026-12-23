#!/usr/bin/env python3
"""Triangle mesh of a prior column store, in the prior frame (x = E - E0, y = N - N0, z absolute), for mesh_pf.

Per column the solid is the union of its ranges; everything below a cell's lowest range is solid too (the ground is
stored as a thin slab; its underside is never seen). Field = signed distance along z to the nearest range boundary
(+ inside), clipped to +-clip; xy cells mean-pooled by --pool; marching cubes at level 0 puts every top at its exact
z_hi (the field is linear in z there) and walls on cell edges. Ranges thinner than --min-thick get their z_lo lowered
(the z sampling must straddle them; the top stays exact). Chunks share their edge samples, so the pieces weld.
Then quadric decimation (fast_simplification, if --reduce > 0) and OBJ out (Assimp reads it).

  python3 store_mesh.py STORE_DIR OUT.ply [--region x0 y0 x1 y1] [--reduce 0.97]
  Two interpreters (marching cubes and the decimator in different envs): OUT.npz (raw V, F) from the first, then
  python store_mesh.py --from-raw RAW.npz OUT.ply --reduce 0.97 with the second.
Needs numpy, scikit-image, trimesh; fast_simplification for --reduce.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import yaml

ap = argparse.ArgumentParser()
ap.add_argument("store", help="store dir, or with --from-raw the raw .npz")
ap.add_argument("out")
ap.add_argument("--region", type=float, nargs=4, default=None, help="prior-frame x0 y0 x1 y1 (m); default whole store")
ap.add_argument("--pool", type=int, default=2, help="xy cells per mesh sample (2 -> 0.1 m)")
ap.add_argument("--dz", type=float, default=0.1)
ap.add_argument("--min-thick", type=float, default=0.2)
ap.add_argument("--clip", type=float, default=0.3)
ap.add_argument("--chunk", type=int, default=128, help="mesh samples per chunk side")
ap.add_argument("--reduce", type=float, default=0.0, help="fast_simplification target_reduction (0 = none)")
ap.add_argument("--origin", type=float, nargs=3, default=None,
                help="subtract this prior-frame point from every vertex (mesh frame = prior - origin; written to "
                     "OUT.origin.yaml). mesh_pf's MICP linearises rotation about the map origin, so keep it near the "
                     "robot's path")
ap.add_argument("--from-raw", action="store_true", help="STORE is a raw .npz (V, F) from an earlier run: decimate only")
a = ap.parse_args()
import trimesh  # noqa: E402


def finish(V, F, t0):
    m = trimesh.Trimesh(V, F, process=False)
    if a.reduce > 0:
        import fast_simplification
        v2, f2 = fast_simplification.simplify(m.vertices.astype(np.float32), m.faces.astype(np.int64),
                                              target_reduction=a.reduce)
        m = trimesh.Trimesh(v2, f2, process=False)
        print(f"[store_mesh] decimated: {len(m.vertices)} verts, {len(m.faces)} tris", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    if a.origin is not None:
        m.vertices = m.vertices - np.asarray(a.origin, np.float64)
        yaml.safe_dump({"frame": "prior - origin (prior: x = E - E0, y = N - N0, z absolute)",
                        "origin": [float(v) for v in a.origin]}, open(Path(a.out).with_suffix(".origin.yaml"), "w"))
    if a.out.endswith(".npz"):
        np.savez(a.out, V=m.vertices.astype(np.float64), F=m.faces.astype(np.int64))
    else:
        m.export(a.out)
    print(f"[store_mesh] wrote {a.out}  ({time.time() - t0:.0f} s)", flush=True)


if a.from_raw:
    r = np.load(a.store)
    finish(r["V"], r["F"], time.time())
    raise SystemExit

from skimage.measure import marching_cubes  # noqa: E402

S = Path(a.store)
meta = yaml.safe_load(open(S / "store.yaml"))
W, H, res = int(meta["width"]), int(meta["height"]), float(meta["res"])
start = np.fromfile(S / "start.bin", np.uint32).astype(np.int64)
z_lo_all = np.fromfile(S / "z_lo.bin", np.float32)
z_hi_all = np.fromfile(S / "z_hi.bin", np.float32)
P = a.pool
step = res * P
if a.region is None:
    gx0, gy0, gx1, gy1 = 0, 0, W // P, H // P
else:
    gx0, gy0 = int(a.region[0] // step), int(a.region[1] // step)
    gx1, gy1 = int(np.ceil(a.region[2] / step)), int(np.ceil(a.region[3] / step))
    gx0, gy0, gx1, gy1 = max(gx0, 0), max(gy0, 0), min(gx1, W // P), min(gy1, H // P)
zmin = float(np.floor((z_hi_all.min() - 1.0) / a.dz) * a.dz)
zmax = float(np.ceil((z_hi_all.max() + 1.0) / a.dz) * a.dz)
zs = zmin + a.dz * np.arange(int(round((zmax - zmin) / a.dz)) + 1)
print(f"[store_mesh] {S.name}: grid {gx1 - gx0} x {gy1 - gy0} samples at {step:.3f} m, z {zmin:.1f}..{zmax:.1f} "
      f"({len(zs)} at {a.dz} m)", flush=True)


def field(cx0, cy0, nx, ny):
    """Mean-pooled clipped signed distance [nx, ny, nz] for mesh samples (cx0.., cy0..)."""
    px = (cx0 * P + np.arange(nx * P))[:, None]
    py = (cy0 * P + np.arange(ny * P))[None, :]
    cell = (py * W + px).ravel()                                     # [nx*P * ny*P], x-major
    s, e = start[cell], start[cell + 1]
    n = e - s
    col = np.repeat(np.arange(len(cell)), n)
    ri = np.repeat(s - np.cumsum(np.r_[0, n[:-1]]), n) + np.arange(n.sum())
    lo, hi = z_lo_all[ri].astype(np.float64), z_hi_all[ri].astype(np.float64)
    lo = np.minimum(lo, hi - a.min_thick)
    lo[np.r_[np.diff(col) != 0, True] if len(col) else []] = -np.inf    # last range of a cell (top first) = lowest
    f = np.full((len(cell), len(zs)), -a.clip, np.float32)
    rank = np.arange(len(col)) - np.repeat(np.cumsum(np.r_[0, n[:-1]]), n)   # index of the range within its cell
    zz = zs[None, :].astype(np.float32)
    for k in range(int(n.max()) if len(n) else 0):                           # each cell at most once per rank
        w = rank == k
        d = np.minimum(zz - lo[w, None].astype(np.float32), hi[w, None].astype(np.float32) - zz)
        c = col[w]
        f[c] = np.maximum(f[c], np.clip(d, -a.clip, a.clip))
    f = f.reshape(nx, P, ny, P, len(zs)).mean(axis=(1, 3))
    return f


V, F, nv = [], [], 0
t0 = time.time()
C = a.chunk
for cx in range(gx0, gx1 - 1, C):
    for cy in range(gy0, gy1 - 1, C):
        nx, ny = min(C + 1, gx1 - cx), min(C + 1, gy1 - cy)           # +1: share the edge sample with the next chunk
        f = field(cx, cy, nx, ny)
        if f.max() <= 0 or f.min() >= 0:
            continue
        v, faces, _, _ = marching_cubes(f, level=0.0, spacing=(step, step, a.dz))
        v[:, 0] += (cx + 0.5) * step
        v[:, 1] += (cy + 0.5) * step
        v[:, 2] += zmin
        V.append(v)
        F.append(faces + nv)
        nv += len(v)
    print(f"[store_mesh] x {min(cx - gx0 + C, gx1 - gx0)}/{gx1 - gx0}: {nv} verts, {sum(len(f) for f in F)} tris, "
          f"{time.time() - t0:.0f} s", flush=True)
V, F = np.concatenate(V), np.concatenate(F)
m = trimesh.Trimesh(V, F, process=False)
m.merge_vertices(digits_vertex=5)
m.update_faces(m.nondegenerate_faces())
m.remove_unreferenced_vertices()
print(f"[store_mesh] welded: {len(m.vertices)} verts, {len(m.faces)} tris", flush=True)
finish(m.vertices, m.faces, t0)
