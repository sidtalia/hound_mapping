#!/usr/bin/env python3
"""Per-voxel shape and intensity features of the bag lidar voxels in the low-structure band (input to structure_class.py).
usage: structure_features.py MAP.npz BAG_LIDAR_INT.npz GROUND.npz OUT.npz [--k 24] [--k2 96] [--hmin 0.12] [--hmax 2.5]

Voxels (aggregate_lidar.py with intensity) are moved to the world frame as in structures.py (alignment, odom tilt plane,
height drift b(t)) and kept when 0.12-2.5 m above the GP ground (MAP's "ground" layer) and hit >= 2 times.
Shape: PCA of the k nearest kept voxels (3D) gives eigenvalues l1 >= l2 >= l3 and
  linearity (l1-l2)/l1 (posts, railing bars), planarity (l2-l3)/l1 (walls), scattering l3/l1 (foliage),
  verticality 1 - |n_z| of the smallest-eigenvalue normal (1 = vertical surface), spread = sqrt(l1) (neighbourhood size).
  The same three at the larger scale --k2 (lin2, pla2, sca2): foliage stays scattered, a wall face stays planar.
Output: en (world E,N), z, xyz_odom (the voxel in the odom frame, for camera projection), first_scan, hag, intensity,
intensity_std, count, lin, pla, sca, vert, spread, lin2, pla2, sca2.
"""
import argparse
import json

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree

ap = argparse.ArgumentParser()
for k in ("map", "lidar", "ground", "out"):
    ap.add_argument(k)
ap.add_argument("--k", type=int, default=24)
ap.add_argument("--k2", type=int, default=96)
ap.add_argument("--hmin", type=float, default=0.12)
ap.add_argument("--hmax", type=float, default=2.5)
a = ap.parse_args()
M, B, G = np.load(a.map), np.load(a.lidar), np.load(a.ground)
A = json.loads(str(M["align"]))
ground = M["ground"] if "ground" in M.files else M["z"]
ground_at = RegularGridInterpolator((M["N"], M["E"]), ground.astype(np.float64), bounds_error=False, fill_value=np.nan)
th = np.radians(A["yaw_deg"])
R2 = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
xyz = B["xyz"].astype(np.float64)
en = xyz[:, :2] @ R2.T + A["origin_en"]
pl = G["plane"]
t_scan = G["scan_t"][0] + B["first_scan"] / 9.9  # approximate time of the voxel's first hit (as structures.py)
zw = xyz[:, 2] + float(G["z0"]) + pl[0] + en @ pl[1:] + np.interp(t_scan, G["scan_t"], G["b_smooth"])
hag = zw - ground_at(en[:, ::-1])
keep = np.isfinite(hag) & (hag > a.hmin) & (hag < a.hmax) & (B["count"] >= 2)
P = np.c_[en[keep], zw[keep]]
print(f"{keep.sum()} voxels in the {a.hmin}-{a.hmax} m band (of {len(xyz)})")
tree = cKDTree(P)
n = len(P)
lin, pla, sca, vert, spread, lin2, pla2, sca2 = (np.zeros(n, np.float32) for _ in range(8))
for s0 in range(0, n, 200_000):
    _, idx = tree.query(P[s0:s0 + 200_000], k=a.k)
    Q = P[idx] - P[idx].mean(1, keepdims=True)
    C = np.einsum("nki,nkj->nij", Q, Q) / a.k
    w, v = np.linalg.eigh(C)  # ascending
    l3, l2, l1 = np.maximum(w[:, 0], 0), np.maximum(w[:, 1], 0), np.maximum(w[:, 2], 1e-12)
    sl = slice(s0, s0 + len(idx))
    lin[sl], pla[sl], sca[sl] = (l1 - l2) / l1, (l2 - l3) / l1, l3 / l1
    vert[sl] = 1.0 - np.abs(v[:, 2, 0])
    spread[sl] = np.sqrt(l1)
    _, idx = tree.query(P[s0:s0 + 200_000], k=a.k2)
    Q = P[idx] - P[idx].mean(1, keepdims=True)
    w = np.linalg.eigvalsh(np.einsum("nki,nkj->nij", Q, Q) / a.k2)
    l1 = np.maximum(w[:, 2], 1e-12)
    lin2[sl], pla2[sl], sca2[sl] = (w[:, 2] - w[:, 1]) / l1, (w[:, 1] - np.maximum(w[:, 0], 0)) / l1, np.maximum(w[:, 0], 0) / l1
np.savez_compressed(a.out, en=P[:, :2].astype(np.float32), z=P[:, 2].astype(np.float32), hag=hag[keep].astype(np.float32),
                    xyz_odom=B["xyz"][keep], first_scan=B["first_scan"][keep],
                    intensity=B["intensity"][keep], intensity_std=B["intensity_std"][keep], count=B["count"][keep],
                    lin=lin, pla=pla, sca=sca, vert=vert, spread=spread, lin2=lin2, pla2=pla2, sca2=sca2)
print(f"median lin {np.median(lin):.2f} pla {np.median(pla):.2f} sca {np.median(sca):.3f} vert {np.median(vert):.2f}")
