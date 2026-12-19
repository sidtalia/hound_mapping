#!/usr/bin/env python3
"""Export the prior (elevation, uncertainty, structures, materials, semantic prior) onto a Jetson map grid.
usage: export_prior.py TEMPLATE.elev.yaml GP.npz STRUCT_CLASS.npz MATERIAL.npz ALIGN.json GROUND.npz SIDECAR.yaml OUT_DIR
                       [--name prior] [--sigma-h 0.5] [--logodds-lidar 2.3] [--logodds-osm 2.3] [--logodds-nearest 0.0]

Frame: the template grid (e.g. maps/Allen_backside_0/hound_tsdf.elev.yaml, frame_id "map") is the LayerCake grid. For
Allen_backside_0 that is this bag's odom frame (checked: the cake's free cells match the prior in bag odom to a robust
std of 0.18 m, vs > 2 m through the bag's /tf_static map). A cell centre (x, y) is moved to the world frame with ALIGN
(en = R(yaw) [x, y] + origin) and the world layers are sampled there. Heights: z_map = z_world - (z0 + plane(en)) - b_med,
the inverse of the odom -> world correction of bag_ground.py with the median drift b (Sid's map matcher handles the rest).
Grid convention: cell (i, j) covers x in [origin_x + j res, origin_x + (j + 1) res), same for y with i; row-major
float32 little-endian, height rows x width columns, like the .elev.f32 / .lethal.f32 files.

Layers (<name>.<layer>.f32, NaN = no prior there unless said otherwise):
  elev        ground elevation (m, map frame). Structures are not in it: they are in lethal / struct_class.
  elev_std    prior std for the Kalman update: sqrt(GP std^2 + (sigma_h |slope|)^2) (m); sigma_h = registration error.
  struct_class 0 ground, 1 building, 2 rigid, 3 vegetation, 4 overhead, 5 transient (structure_class.py), -1 none.
  lethal      1 free, 0 lethal (building, rigid, vegetation): the lethal-overlay format; <name>.lethal.yaml loads with
              nvblox lethal_map_path as is (no polygons -> the mask is used). Out of the prior = free.
              Transients and overhead are free (Sid: transients stay out of the prior).
  material    0 paved, 1 grass, 2 structure (material_map.py), -1 none.
  material_source 0 lidar intensity, 1 OSM, 2 nearest labelled cell, -1 none.
  grass_logodds  prior log-odds of grass vs paved for the semantic filter: +-L by the material source (--logodds-*),
              0 on structure cells and where there is no prior.
<name>.yaml lists the layers, the grid, the frame, the transform and the inputs (with sha256). The traction side-car is
copied next to it.
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import yaml
from scipy.interpolate import RegularGridInterpolator

ap = argparse.ArgumentParser()
for k in ("template", "gp", "struct", "material", "align", "ground", "sidecar", "out"):
    ap.add_argument(k)
ap.add_argument("--name", default="prior")
ap.add_argument("--sigma-h", type=float, default=0.5)
ap.add_argument("--logodds-lidar", type=float, default=2.3)
ap.add_argument("--logodds-osm", type=float, default=2.3)
ap.add_argument("--logodds-nearest", type=float, default=0.0)
a = ap.parse_args()
T = yaml.safe_load(open(a.template))
W, H, res, ox0, oy0 = int(T["width"]), int(T["height"]), float(T["resolution"]), float(T["origin_x"]), float(T["origin_y"])
GP, SC, MA, A, G = np.load(a.gp), np.load(a.struct), np.load(a.material), json.load(open(a.align)), np.load(a.ground)
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)

# map cell centres -> world
X, Y = np.meshgrid(ox0 + (np.arange(W) + 0.5) * res, oy0 + (np.arange(H) + 0.5) * res)
th = np.radians(A["yaw_deg"])
c, s = np.cos(th), np.sin(th)
o = np.array(A["origin_en"], float)
Ew, Nw = c * X - s * Y + o[0], s * X + c * Y + o[1]
q = np.stack([Nw, Ew], -1)
pl, z0, bmed = G["plane"], float(G["z0"]), float(np.median(G["b_smooth"]))
z_corr = z0 + pl[0] + pl[1] * Ew + pl[2] * Nw + bmed

E, N = GP["E"], GP["N"]
ground = GP["ground"] if "ground" in GP.files else GP["z"]
gres = float(E[1] - E[0])
dzy, dzx = np.gradient(ground.astype(np.float64), gres)
lin = lambda v: RegularGridInterpolator((N, E), v.astype(np.float64), bounds_error=False, fill_value=np.nan)(q)
elev = lin(ground) - z_corr
std = np.sqrt(lin(GP["std"]) ** 2 + (a.sigma_h * lin(np.hypot(dzx, dzy))) ** 2)


def nearest(EE, NN, v, fill=-1):
    i = np.round((Nw - NN[0]) / (NN[1] - NN[0])).astype(int)
    j = np.round((Ew - EE[0]) / (EE[1] - EE[0])).astype(int)
    ok = (i >= 0) & (i < len(NN)) & (j >= 0) & (j < len(EE))
    r = np.full(Nw.shape, fill, np.float32)
    r[ok] = v[i[ok], j[ok]]
    return r


inside = np.isfinite(elev)
cls = nearest(SC["E"], SC["N"], SC["cls"])
cls[~inside] = -1
mat = nearest(MA["E"], MA["N"], MA["label"])
src = nearest(MA["E"], MA["N"], MA["source"])
lethal = np.where(np.isin(cls, [1, 2, 3]), 0.0, 1.0).astype(np.float32)
L = np.select([src == 0, src == 1, src == 2], [a.logodds_lidar, a.logodds_osm, a.logodds_nearest], 0.0)
grass_lo = np.where(mat == 1, L, np.where(mat == 0, -L, 0.0))
layers = {
    "elev": (elev, "ground elevation, m, map frame; NaN = no prior"),
    "elev_std": (std, f"prior std, m: sqrt(GP std^2 + ({a.sigma_h} |slope|)^2); NaN = no prior"),
    "struct_class": (cls, "0 ground, 1 building, 2 rigid, 3 vegetation, 4 overhead, 5 transient, -1 none"),
    "lethal": (lethal, "1 free, 0 lethal (building, rigid, vegetation); out of the prior = free"),
    "material": (mat, "0 paved, 1 grass, 2 structure, -1 none"),
    "material_source": (src, "0 lidar intensity, 1 OSM, 2 nearest labelled cell, -1 none"),
    "grass_logodds": (grass_lo, "prior log-odds grass vs paved (+ grass); 0 = no prior"),
}
files = {}
for k, (v, desc) in layers.items():
    fn = f"{a.name}.{k}.f32"
    np.ascontiguousarray(v, dtype="<f4").tofile(out / fn)
    files[k] = {"file": fn, "meaning": desc}
grid = {"frame_id": T.get("frame_id", "map"), "width": W, "height": H, "resolution": res, "origin_x": ox0, "origin_y": oy0}

# lethal overlay yaml in the existing format (no polygons -> raw mask)
with open(out / f"{a.name}.lethal.yaml", "w") as f:
    f.write("# Lethal overlay from the prior (export_prior.py). mask: 1 = free, 0 = lethal. Out-of-bounds treated as free.\n"
            "# Lethal = building, rigid (walls, pillars, railings, steps, trunks), vegetation (bushes). No polygons.\n")
    yaml.safe_dump({**grid, "lethal_f32": files["lethal"]["file"]}, f, sort_keys=False)

sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
inputs = {k: {"path": str(Path(getattr(a, k)).resolve()), "sha256_16": sha(getattr(a, k))}
          for k in ("template", "gp", "struct", "material", "align", "ground", "sidecar")}
shutil.copy(a.sidecar, out / Path(a.sidecar).name)
meta = {
    "description": "Prior map for hound_mapping (prototype). Grid = the template LayerCake grid; heights in the map frame.",
    **grid,
    "layers": files,
    "lethal_yaml": f"{a.name}.lethal.yaml",
    "traction_sidecar": Path(a.sidecar).name,
    "transform": {"note": "map cell (x, y) -> world: en = R(yaw) [x, y] + origin_en; z_map = z_world - (z0 + plane) - b_med",
                  "yaw_deg": float(A["yaw_deg"]), "origin_en": [float(v) for v in o], "z0": z0,
                  "plane": [float(v) for v in pl], "b_med": bmed},
    "params": {"sigma_h": a.sigma_h, "grass_logodds": {"lidar": a.logodds_lidar, "osm": a.logodds_osm, "nearest": a.logodds_nearest}},
    "inputs": inputs,
}
with open(out / f"{a.name}.yaml", "w") as f:
    f.write("# Prior map export (hound_mapping/utilities/tools/export_prior.py). Float32 little-endian, row-major (height x width).\n")
    yaml.safe_dump(meta, f, sort_keys=False)
area = lambda m: m.sum() * res * res
print(f"grid {W}x{H} @ {res} m; prior covers {area(inside):.0f} m2 ({inside.mean():.2f} of the grid); "
      f"lethal {area(lethal == 0):.0f} m2; materials paved {area(mat == 0):.0f} grass {area(mat == 1):.0f} structure {area(mat == 2):.0f} m2")
print(f"elev_std median {np.nanmedian(std):.3f} m; b_med {bmed:+.3f} m")
