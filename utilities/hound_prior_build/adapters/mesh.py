"""Mesh (glTF/GLB, OBJ, PLY, STL, ... via trimesh) -> column runs.

Placement: `georef: {E0, N0, z0, yaw_deg, scale}` after `up` (y for glTF, whose +y is up; z otherwise).
Labels: regex on "<node> <geometry> <material>" names through `label_map` ([[regex, class], ...], first match wins),
else `default_class` (rigid). `material_map` ([[regex, material id], ...]) overrides the class's material (e.g. a
path mesh named by surface). Nodes labelled door / elevator are marks (see ifc.py), at the `storeys` heights given
(absolute z list) for elevators. Each node is one element for solid filling (geometry.py), so closed parts fill and
open surfaces (scans) stay surfaces.
"""
import re

import numpy as np

from ..geometry import cat_runs, triangles_to_runs
from .ifc import MARKS, _mark_runs
from .. import require


def mesh_runs(cfg, grid, classes, log=print):
    require("trimesh", "mesh")
    import trimesh
    path = cfg["path"]
    sc = trimesh.load(path, force="scene")
    up = cfg.get("up", "y" if str(path).lower().endswith((".gltf", ".glb")) else "z")
    Rup = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float) if up == "y" else np.eye(3)
    g = cfg.get("georef", {})
    th, s = np.radians(g.get("yaw_deg", 0.0)), g.get("scale", 1.0)
    Ryaw = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]]) * s
    t = np.array([g.get("E0", 0.0), g.get("N0", 0.0), g.get("z0", 0.0)])
    lmap = [(re.compile(r), k) for r, k in cfg.get("label_map", [])]
    default = cfg.get("default_class", "rigid")
    mmap = [(re.compile(r), int(k)) for r, k in cfg.get("material_map", [])]
    V, F, lab, mat, elem, marks, counts = [], [], [], [], [], [], {}
    nv = 0
    for eid, node in enumerate(sc.graph.nodes_geometry):
        T, gname = sc.graph[node]
        m = sc.geometry[gname]
        if not isinstance(m, trimesh.Trimesh) or len(m.faces) == 0:
            continue
        mname = getattr(getattr(m.visual, "material", None), "name", "") or ""
        key = f"{node} {gname} {mname}"
        name = next((k for r, k in lmap if r.search(key)), default)
        v = trimesh.transform_points(m.vertices, T) @ Rup.T @ Ryaw.T + t
        fc = np.asarray(m.faces, np.int64)
        if cfg.get("_region"):                              # tile-set region: drop triangles outside (+1 m)
            E0, N0, E1, N1 = cfg["_region"]
            tx, ty = v[fc, 0], v[fc, 1]
            fc = fc[(tx.max(1) >= E0 - 1) & (tx.min(1) <= E1 + 1) & (ty.max(1) >= N0 - 1) & (ty.min(1) <= N1 + 1)]
            if len(fc) == 0:
                continue
        counts[name] = counts.get(name, 0) + 1
        if name in MARKS:
            marks.append((name, v, fc))
            continue
        V.append(v)
        F.append(fc + nv)
        nv += len(v)
        lab.append(np.full(len(fc), classes.id(name), np.int16))
        mat.append(np.full(len(fc), next((k for r, k in mmap if r.search(key)), classes.material(name)), np.int16))
        elem.append(np.full(len(fc), eid, np.int64))
    log(f"  mesh: nodes per class {counts}")
    runs = []
    if V:
        V, F, lab, mat, elem = (np.concatenate(a) for a in (V, F, lab, mat, elem))
        # blocks of chunk_m (memory: a campus ground at 5 cm is ~10^8 ray hits): a block takes the triangles that
        # overlap it and keeps the runs of its own cells, so every cell sees all the triangles above it
        B = float(cfg.get("chunk_m", grid.tile_m))          # one tile per block (a multiple of tile_m also works)
        txy = V[F][:, :, :2]
        lo, hi = txy.min(1), txy.max(1)
        b0, b1 = np.floor(lo.min(0) / B).astype(int), np.floor(hi.max(0) / B).astype(int)
        nb = 0
        for bj in range(b0[1], b1[1] + 1):
            for bi in range(b0[0], b1[0] + 1):
                x0, y0 = bi * B, bj * B
                sel = (hi[:, 0] >= x0) & (lo[:, 0] <= x0 + B) & (hi[:, 1] >= y0) & (lo[:, 1] <= y0 + B)
                if not sel.any():
                    continue
                r = triangles_to_runs(V, F[sel], lab[sel], mat[sel], elem[sel], grid.res, cfg.get("step", grid.res),
                                      clip=(x0 - grid.res, y0 - grid.res, x0 + B + grid.res, y0 + B + grid.res))
                c0, c1 = int(round(x0 / grid.res)), int(round(y0 / grid.res))
                nc = int(round(B / grid.res))
                k = (r["gx"] >= c0) & (r["gx"] < c0 + nc) & (r["gy"] >= c1) & (r["gy"] < c1 + nc)
                if cfg.get("_region"):
                    E0, N0, E1, N1 = (np.asarray(cfg["_region"], float) / grid.res).astype(np.int64)
                    k &= (r["gx"] >= E0) & (r["gx"] < E1) & (r["gy"] >= N0) & (r["gy"] < N1)
                runs.append({kk: v[k] for kk, v in r.items()})
                nb += 1
        log(f"  mesh: {len(F)} triangles in {nb} blocks of {B:.0f} m")
    storeys = [(str(z), float(z)) for z in cfg.get("storeys", [])]
    mk = _mark_runs(marks, storeys, grid, classes)
    meta = {"node_counts": counts, "up": up, "georef": g}
    if cfg.get("_blocks"):                                  # builder tiles each block on its own (memory)
        return {"blocks": [r for r in runs if len(r["gx"])], "marks": mk}, meta
    return cat_runs(runs + [mk]), meta
