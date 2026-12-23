#!/usr/bin/env python3
"""Refine the hand alignment (odom -> local EN around ref lat/lon) against 3DEP, then compare ground heights.
usage: refine_align.py MANUAL.json BAG_LIDAR.npz DEP.npz SIGNALS.npz OUT.npz

1. xy + yaw: chamfer score of the bag's tall points (walls, > 1.5 m above local ground) against the 3DEP tall mask
   edges, over yaw +-6 deg and xy +-6 m around the hand alignment.
2. z: bag ground (lowest voxel per 0.5 m cell) vs 3DEP ground (class 2, linear interpolation): fit dz = a + b*E + c*N.
"""
import json
import sys

import numpy as np
from scipy import ndimage
from scipy.interpolate import LinearNDInterpolator

man, lid, dep, sig, out = sys.argv[1:6]
M, B, D, S = json.load(open(man)), np.load(lid), np.load(dep), np.load(sig)
yaw0, o0 = M["odom_yaw_from_east_deg"], np.array(M["odom_origin_EN_m_from_ref"])
xyz = B["xyz"].astype(np.float64)
res = 0.25


def to_en(p, yaw, o):
    th = np.radians(yaw)
    return p @ np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]]) + o


# bag: tall points and ground cells (odom frame)
half = 40.0
n = int(2 * half / res)
ix, iy = ((xyz[:, 0] + half) / res).astype(int), ((xyz[:, 1] + half) / res).astype(int)
ok = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n) & (B["count"] >= 2)
mx, mn = np.full((n, n), -1e9), np.full((n, n), 1e9)
np.maximum.at(mx, (iy[ok], ix[ok]), xyz[ok, 2]); np.minimum.at(mn, (iy[ok], ix[ok]), xyz[ok, 2])
lg = ndimage.minimum_filter(mn, size=int(3 / res))
h = np.where((mx > -1e8) & (lg < 1e8), mx - lg, 0)
r, c = np.nonzero(h > 1.5)
tall_b = np.stack([(c + 0.5) * res - half, (r + 0.5) * res - half], 1)
r, c = np.nonzero(mn < 1e8)
ground_b = np.stack([(c + 0.5) * res - half, (r + 0.5) * res - half, mn[r, c]], 1)

# 3DEP: tall mask (max z - ground > 1.5 m) and its distance transform
hd = 80.0
nd = int(2 * hd / res)
jx, jy = ((D["x_e"] + hd) / res).astype(int), ((D["y_e"] + hd) / res).astype(int)
okd = (jx >= 0) & (jx < nd) & (jy >= 0) & (jy < nd) & (D["classification"] != 7) & (D["classification"] != 18)
g = D["classification"] == 2
interp = LinearNDInterpolator(np.stack([D["x_e"][g], D["y_e"][g]], 1), D["z"][g])
gx = (np.arange(nd) + 0.5) * res - hd
GX, GY = np.meshgrid(gx, gx)
ground_d = interp(GX, GY)
mxd = np.full((nd, nd), -1e9)
np.maximum.at(mxd, (jy[okd], jx[okd]), D["z"][okd])
tall_d = (mxd - np.nan_to_num(ground_d, nan=1e9)) > 1.5
dist = ndimage.distance_transform_edt(~tall_d) * res


def score(yaw, o):
    p = to_en(tall_b, yaw, o)
    kx, ky = ((p[:, 0] + hd) / res).astype(int), ((p[:, 1] + hd) / res).astype(int)
    k = (kx >= 0) & (kx < nd) & (ky >= 0) & (ky < nd)
    return np.mean(np.minimum(dist[ky[k], kx[k]], 2.0))  # truncated chamfer (m)


s0 = score(yaw0, o0)
best = (s0, yaw0, o0)
for yaw in np.arange(yaw0 - 6, yaw0 + 6.01, 0.5):
    for dx in np.arange(-6, 6.01, 0.25):
        for dy in np.arange(-6, 6.01, 0.25):
            sc = score(yaw, o0 + [dx, dy])
            if sc < best[0]:
                best = (sc, yaw, o0 + [dx, dy])
_, yb, ob = best
for yaw in np.arange(yb - 0.5, yb + 0.51, 0.1):  # fine pass
    for dx in np.arange(-0.25, 0.26, 0.05):
        for dy in np.arange(-0.25, 0.26, 0.05):
            sc = score(yaw, ob + [dx, dy])
            if sc < best[0]:
                best = (sc, yaw, ob + [dx, dy])
sc, yaw, o = best
print(f"chamfer (truncated 2 m): hand {s0:.3f} m -> refined {sc:.3f} m; yaw {yaw0} -> {yaw:.2f} deg; "
      f"origin {o0.round(2)} -> {o.round(2)} (moved {np.linalg.norm(o - o0):.2f} m)")

# ground heights
pg = to_en(ground_b[:, :2], yaw, o)
zd = interp(pg)
okg = np.isfinite(zd)
dz = zd[okg] - ground_b[okg, 2]
A = np.c_[np.ones(okg.sum()), pg[okg]]
coef = np.linalg.lstsq(A, dz, rcond=None)[0]
for _ in range(3):  # robust: refit on inliers
    rr = dz - A @ coef
    keep = np.abs(rr - np.median(rr)) < 3 * 1.4826 * np.median(np.abs(rr - np.median(rr)))
    coef = np.linalg.lstsq(A[keep], dz[keep], rcond=None)[0]
rr = dz - A @ coef
print(f"ground: {okg.sum()} bag cells over 3DEP ground; z offset {coef[0]:.2f} m, tilt {np.degrees(np.arctan(coef[1])):.2f} deg (E) "
      f"{np.degrees(np.arctan(coef[2])):.2f} deg (N)")
print(f"residual after offset+tilt: median {np.median(rr):+.3f} m, MAD {1.4826 * np.median(np.abs(rr - np.median(rr))):.3f} m, "
      f"p10/p90 {np.percentile(rr, 10):+.3f}/{np.percentile(rr, 90):+.3f} m")
# along the driven path: wheel contact height = EKF z - axle height (0.098 m) vs 3DEP ground
pe = S["ekf/pos"][::20]
pp = to_en(pe[:, :2], yaw, o)
zp = interp(pp) - (coef[0] + coef[1] * pp[:, 0] + coef[2] * pp[:, 1])
rp = zp - (pe[:, 2] - 0.098)
okp = np.isfinite(rp)
print(f"along path ({okp.sum()} samples): 3DEP ground - (EKF z - 0.098): median {np.median(rp[okp]):+.3f} m, "
      f"MAD {1.4826 * np.median(np.abs(rp[okp] - np.median(rp[okp]))):.3f} m, p5/p95 {np.percentile(rp[okp], 5):+.3f}/{np.percentile(rp[okp], 95):+.3f}")
t_s = (S["ekf/t"][::20] - S["ekf/t"][0])[okp]
q = np.array_split(np.arange(okp.sum()), 6)
print("path residual median by time sixth:", [f"{t_s[i[0]]:.0f}s:{np.median(rp[okp][i]):+.3f}" for i in q])
np.savez(out, yaw_deg=yaw, origin_en=o, z_plane=coef, ref_lat=M["ref_lat"], ref_lon=M["ref_lon"], chamfer=sc)
