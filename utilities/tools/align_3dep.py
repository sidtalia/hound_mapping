#!/usr/bin/env python3
"""Coarse global alignment of the bag's odom-frame lidar map to 3DEP: rotate the bag's tall-structure mask
(height above local ground > --tall m) over yaw and FFT-correlate it with the 3DEP mask for translation.
usage: align_3dep.py BAG_LIDAR.npz DEP.npz OUT.npz [--res 0.5] [--tall 1.5]"""
import argparse
import numpy as np
from scipy import ndimage
from scipy.signal import fftconvolve

ap = argparse.ArgumentParser()
ap.add_argument("bag"), ap.add_argument("dep"), ap.add_argument("out")
ap.add_argument("--res", type=float, default=0.5); ap.add_argument("--tall", type=float, default=1.5)
a = ap.parse_args()
B, D = np.load(a.bag), np.load(a.dep)


def grid(x, y, z, res, half, fn):
    n = int(2 * half / res)
    ix, iy = ((x + half) / res).astype(int), ((y + half) / res).astype(int)
    ok = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n)
    img = np.full((n, n), np.nan)
    fn.at(img, (iy[ok], ix[ok]), z[ok])
    return img


def tall_mask(x, y, z, res, half, ground_img=None):
    mx = grid(x, y, z, res, half, np.fmax)
    if ground_img is None:  # local ground = 3 m min filter of per-cell minimum
        mn = grid(x, y, z, res, half, np.fmin)
        g = ndimage.minimum_filter(np.nan_to_num(mn, nan=1e9), size=int(3 / res))
        g[g > 1e8] = np.nan
    else:
        g = ground_img
    return np.nan_to_num(mx - g, nan=0.0) > a.tall, np.isfinite(mx)


# 3DEP: ground surface from class-2 points (nearest fill under buildings), tall = max z - ground
half_d = 80.0
gz = D["classification"] == 2
gmin = grid(D["x_e"][gz], D["y_e"][gz], D["z"][gz], a.res, half_d, np.fmin)
idx = ndimage.distance_transform_edt(np.isnan(gmin), return_distances=False, return_indices=True)
ground_d = gmin[tuple(idx)]
tall_d, seen_d = tall_mask(D["x_e"], D["y_e"], D["z"], a.res, half_d, ground_d)

xyz = B["xyz"].astype(np.float64)
c = xyz[:, :2].mean(0)
half_b = 40.0
best = (-1, None)
scores = []
for yaw in np.arange(0, 360, 1.0):
    th = np.radians(yaw)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    p = (xyz[:, :2] - c) @ R.T
    tb, seen_b = tall_mask(p[:, 0], p[:, 1], xyz[:, 2], a.res, half_b)
    kb = (tb.astype(float) - 0.5 * seen_b)  # tall = +0.5, observed-but-flat = -0.5, unseen = 0
    kd = (tall_d.astype(float) - 0.5 * seen_d)
    corr = fftconvolve(kd, kb[::-1, ::-1], mode="same")
    i = np.unravel_index(np.argmax(corr), corr.shape)
    scores.append((yaw, corr[i]))
    if corr[i] > best[0]:
        shift = (np.array(i[::-1]) - np.array(corr.shape[::-1]) // 2) * a.res  # (x, y) of bag centre in 3DEP frame
        best = (corr[i], yaw, shift)
sc = np.array(scores)
order = np.argsort(-sc[:, 1])
print("top yaws:", [(int(sc[j, 0]), round(sc[j, 1], 1)) for j in order[:8]])
print(f"best yaw {best[1]:.0f} deg, bag centre -> 3DEP ({best[2][0]:.1f}, {best[2][1]:.1f}) m; score {best[0]:.1f}, "
      f"runner-up ratio {sc[order[1], 1] / best[0]:.3f} (yaw {sc[order[1], 0]:.0f})")
th = np.radians(best[1])
R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
t = best[2] - R @ c  # 3DEP_xy = R @ odom_xy + t
np.savez(a.out, yaw_deg=best[1], R=R, t=t, scores=sc, res=a.res)
print("odom -> 3DEP: yaw", best[1], "t", t.round(2))
