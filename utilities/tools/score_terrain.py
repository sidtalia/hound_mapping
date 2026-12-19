#!/usr/bin/env python3
"""Score terrain maps against the car's own height (never used in fitting).
usage: score_terrain.py SIGNALS.npz MAP.npz [MAP.npz ...]

Reference: drift-corrected EKF base_link height (stored by gp_terrain.py as wheel_ground + BASE_HEIGHT).
  centre  : map height under base_link + BASE_HEIGHT
  4-wheel : mean map height under the four tire contacts (wheelbase 0.552, track 0.495, EKF heading) + BASE_HEIGHT
Reports the median offset and the rms about it (the offset is a datum choice, the rms is the map error + reference noise).
"""
import json
import sys

import numpy as np
from scipy.interpolate import RegularGridInterpolator

BASE_HEIGHT, HALF_WB, HALF_TR = 0.42, 0.276, 0.2475
S = np.load(sys.argv[1])
q = S["ekf/quat"][::10]
yaw_odom = np.arctan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
print(f"{'map':28s} {'centre med':>10s} {'rms':>7s} {'4-wheel med':>11s} {'rms':>7s} {'p95 |err|':>9s}")
for path in sys.argv[2:]:
    M = np.load(path)
    A = json.loads(str(M["align"]))
    f = RegularGridInterpolator((M["N"], M["E"]), M["z"], bounds_error=False, fill_value=np.nan)
    P, ref = M["path_en"], M["wheel_ground"] + BASE_HEIGHT
    yaw = yaw_odom + np.radians(A["yaw_deg"])
    c, s = np.cos(yaw), np.sin(yaw)
    hs = []
    for dx, dy in ((HALF_WB, HALF_TR), (HALF_WB, -HALF_TR), (-HALF_WB, HALF_TR), (-HALF_WB, -HALF_TR)):
        hs.append(f(np.stack([P[:, 1] + s * dx + c * dy, P[:, 0] + c * dx - s * dy], 1)))
    four = np.mean(hs, 0) + BASE_HEIGHT
    cen = f(P[:, ::-1]) + BASE_HEIGHT
    out = []
    for pred in (cen, four):
        r = pred - ref
        r = r[np.isfinite(r)]
        out += [np.median(r), np.sqrt(np.mean((r - np.median(r)) ** 2)), np.percentile(np.abs(r - np.median(r)), 95)]
    print(f"{path.split('/')[-1]:28s} {out[0]:+10.3f} {out[1]:7.4f} {out[3]:+11.3f} {out[4]:7.4f} {out[5]:9.4f}")
